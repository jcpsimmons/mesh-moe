package cli

import (
	"context"
	"fmt"
	"io"
	"math"
	"regexp"
	"strings"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func newChat(g *globals) *cobra.Command {
	var maxTokens, keep int
	cmd := &cobra.Command{
		Use:   "chat",
		Short: "Multi-turn chat under the live aura graph",
		Long: `chat puts the whole flex on one screen: the live aura graph on top (peers,
GPUs, layer placement, animated traffic) and a multi-turn conversation below
it, with your prompt at the bottom. Each reply reports decode tok/s and how
much crossed the mTLS tunnel.

enter sends · pgup/pgdn scroll · ctrl+l clears · esc / ctrl+c quit`,
		RunE: func(*cobra.Command, []string) error {
			cl, closeFn, err := g.control()
			if err != nil {
				return err
			}
			defer closeFn()
			in := textinput.New()
			in.Placeholder = "ask the swarm something…"
			in.Prompt = "› "
			in.PromptStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("#5FD7FF")).Bold(true)
			in.CharLimit = 4000
			in.Focus()
			m := &chatModel{
				cl: cl, maxTokens: maxTokens, keep: keep, in: in,
				g: &graphModel{cl: cl, addr: g.cfg.Node.ControlAddr, embedded: true},
			}
			_, err = tea.NewProgram(m, tea.WithAltScreen(), tea.WithMouseCellMotion()).Run()
			return err
		},
	}
	cmd.Flags().IntVar(&maxTokens, "max-tokens", 512, "tokens per reply")
	cmd.Flags().IntVar(&keep, "history", 12, "earlier turns sent with each prompt")
	return cmd
}

type chatTurn struct {
	user  bool
	text  string
	stats string
	err   string
}

type (
	genTok struct {
		id uint64
		s  string
	}
	genEnd struct {
		id uint64
		s  *mogv1.GenerateStats
	}
	genErr struct {
		id  uint64
		err error
	}
	genClosed struct{ id uint64 }
)

type chatModel struct {
	cl        mogv1.LocalControlServiceClient
	g         *graphModel
	in        textinput.Model
	vp        viewport.Model
	turns     []chatTurn
	busy      bool
	genID     uint64
	ch        chan tea.Msg
	cancel    context.CancelFunc
	w, h      int
	maxTokens int
	keep      int
	ready     bool
	queued    []string // prompts typed while a reply was streaming
}

func (m *chatModel) Init() tea.Cmd { return tea.Batch(m.g.Init(), textinput.Blink) }

func listen(id uint64, ch chan tea.Msg) tea.Cmd {
	return func() tea.Msg {
		msg, ok := <-ch
		if !ok {
			return genClosed{id: id}
		}
		return msg
	}
}

func (m *chatModel) send(prompt string) tea.Cmd {
	var clean []*mogv1.ChatTurn
	for i := 0; i+1 < len(m.turns); i += 2 {
		u, a := m.turns[i], m.turns[i+1]
		if !u.user || a.user || a.err != "" || a.text == "" {
			continue
		}
		clean = append(clean,
			&mogv1.ChatTurn{Role: "user", Content: u.text},
			&mogv1.ChatTurn{Role: "assistant", Content: a.text},
		)
	}
	if m.keep > 0 && len(clean) > m.keep {
		clean = clean[len(clean)-m.keep:]
		if len(clean) > 0 && clean[0].GetRole() != "user" {
			clean = clean[1:]
		}
	}
	hist := clean
	m.turns = append(m.turns, chatTurn{user: true, text: prompt}, chatTurn{})
	m.busy = true
	m.genID++
	gid := m.genID
	ctx, cancel := context.WithCancel(context.Background())
	m.cancel = cancel
	ch := make(chan tea.Msg, 256)
	m.ch = ch
	go func() {
		defer close(ch)
		st, err := m.cl.Generate(ctx, &mogv1.GenerateRequest{Prompt: prompt, MaxTokens: uint32(m.maxTokens), History: hist})
		if err != nil {
			ch <- genErr{id: gid, err: err}
			return
		}
		for {
			ev, err := st.Recv()
			if err == io.EOF {
				return
			}
			if err != nil {
				ch <- genErr{id: gid, err: err}
				return
			}
			if ev.GetDone() {
				ch <- genEnd{id: gid, s: ev.GetStats()}
				return
			}
			ch <- genTok{id: gid, s: ev.GetText()}
		}
	}()
	return listen(gid, ch)
}

func (m *chatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.w, m.h = msg.Width, msg.Height
		m.g.w = msg.Width
		m.in.Width = msg.Width - 4
		m.layout()
		return m, nil
	case tea.KeyMsg:
		switch msg.String() {
		case "ctrl+c", "esc":
			if m.cancel != nil {
				m.cancel()
			}
			return m, tea.Quit
		case "ctrl+l":
			if !m.busy {
				m.turns = nil
				m.refresh()
			}
			return m, nil
		case "pgup", "pgdown", "ctrl+u", "ctrl+d":
			var c tea.Cmd
			m.vp, c = m.vp.Update(msg)
			return m, c
		case "enter":
			p := strings.TrimSpace(m.in.Value())
			if p == "" {
				return m, nil
			}
			m.in.Reset()
			if m.busy {
				m.queued = append(m.queued, p)
				return m, nil
			}
			c := m.send(p)
			m.refresh()
			return m, c
		}
	case tea.MouseMsg:
		var c tea.Cmd
		m.vp, c = m.vp.Update(msg)
		return m, c
	case frameMsg, topoMsg:
		_, c := m.g.Update(msg)
		if _, ok := msg.(topoMsg); ok {
			m.layout() // graph height can change when peers come and go
		}
		return m, c
	case genTok:
		if msg.id != m.genID {
			return m, nil
		}
		m.turns[len(m.turns)-1].text += msg.s
		m.refresh()
		return m, listen(m.genID, m.ch)
	case genEnd:
		if msg.id != m.genID {
			return m, nil
		}
		s := msg.s
		m.turns[len(m.turns)-1].stats = fmt.Sprintf("%.1f tok/s · %d tokens · %s over the tunnel · %.0f RPC frames/token",
			s.GetGenTokensPerSec(), s.GetGeneratedTokens(), human(s.GetBytesFetched()),
			float64(s.GetRemoteCalls())/math.Max(1, float64(s.GetGeneratedTokens())))
		m.busy = false
		m.refresh()
		return m, listen(m.genID, m.ch)
	case genErr:
		if msg.id != m.genID {
			return m, nil
		}
		m.turns[len(m.turns)-1].err = msg.err.Error()
		m.busy = false
		m.refresh()
		return m, listen(m.genID, m.ch)
	case genClosed:
		if msg.id != m.genID {
			return m, nil
		}
		m.busy = false
		if len(m.queued) > 0 {
			p := m.queued[0]
			m.queued = m.queued[1:]
			c := m.send(p)
			m.refresh()
			return m, c
		}
		return m, nil
	}
	var c tea.Cmd
	m.in, c = m.in.Update(msg)
	cmds = append(cmds, c)
	return m, tea.Batch(cmds...)
}

// layout sizes the transcript to whatever the graph leaves.
func (m *chatModel) layout() {
	if m.w == 0 {
		return
	}
	gh := 0
	if m.g.topo != nil {
		gh = strings.Count(m.g.render(), "\n") + 1
	} else {
		gh = 2
	}
	vh := max(3, m.h-gh-3) // separator, input, help
	if !m.ready {
		m.vp = viewport.New(m.w, vh)
		m.ready = true
	} else {
		m.vp.Width, m.vp.Height = m.w, vh
	}
	m.refresh()
}

var (
	youStyle   = lipgloss.NewStyle().Foreground(lipgloss.Color("#5FD7FF")).Bold(true)
	modelStyle = lipgloss.NewStyle().Foreground(lipgloss.Color("#FF875F")).Bold(true)
	dimStyle   = lipgloss.NewStyle().Faint(true)
	errStyle   = lipgloss.NewStyle().Foreground(lipgloss.Color("#FF5F5F"))
)

func (m *chatModel) refresh() {
	if !m.ready {
		return
	}
	wrap := lipgloss.NewStyle().Width(max(20, m.w-4)).PaddingLeft(2)
	var b strings.Builder
	if len(m.turns) == 0 {
		b.WriteString(dimStyle.Render("  Each reply runs across every GPU in the aura graph above. Watch the link light up while it streams.") + "\n")
	}
	for i, t := range m.turns {
		if t.user {
			b.WriteString(youStyle.Render(" you") + "\n" + wrap.Render(t.text) + "\n\n")
			continue
		}
		b.WriteString(modelStyle.Render(" swarm") + "\n")
		switch {
		case t.text == "" && t.err == "" && m.busy && i == len(m.turns)-1:
			b.WriteString(dimStyle.Render("  high-IQ routing across the mesh…") + "\n")
		case t.text != "":
			b.WriteString(wrap.Render(mdLite(t.text)) + "\n")
		}
		if t.err != "" {
			b.WriteString(wrap.Inherit(errStyle).Render(t.err) + "\n")
		}
		if t.stats != "" {
			b.WriteString(dimStyle.Render("  "+t.stats) + "\n")
		}
		b.WriteString("\n")
	}
	m.vp.SetContent(b.String())
	m.vp.GotoBottom()
}

func (m *chatModel) View() string {
	if m.w == 0 {
		return "\n  starting…"
	}
	graph := m.g.View()
	sep := dimStyle.Render(strings.Repeat("─", 2)+" chat ") + dimStyle.Render(strings.Repeat("─", max(0, m.w-9)))
	help := "enter send · pgup/pgdn scroll · ctrl+l clear · esc quit"
	if m.busy {
		q := ""
		if n := len(m.queued); n > 0 {
			q = fmt.Sprintf(" · %d queued", n)
		}
		help = modelStyle.Render("● maxxing across the mesh") + dimStyle.Render(q+" · esc quit")
	} else {
		help = dimStyle.Render(help)
	}
	return lipgloss.JoinVertical(lipgloss.Left, graph, sep, m.vp.View(), m.in.View(), help)
}

var (
	boldRe   = regexp.MustCompile(`\*\*([^*\n]+)\*\*`)
	codeRe   = regexp.MustCompile("`([^`\n]+)`")
	headRe   = regexp.MustCompile(`(?m)^#{1,6}\s+(.+)$`)
	bulletRe = regexp.MustCompile(`(?m)^(\s*)[-*]\s+`)
	boldSt   = lipgloss.NewStyle().Bold(true)
	codeSt   = lipgloss.NewStyle().Foreground(lipgloss.Color("#AFD75F"))
)

// mdLite renders the markdown models actually emit in chat: bold, inline
// code, headings and bullets.
func mdLite(s string) string {
	s = headRe.ReplaceAllStringFunc(s, func(m string) string { return boldSt.Render(headRe.FindStringSubmatch(m)[1]) })
	s = boldRe.ReplaceAllStringFunc(s, func(m string) string { return boldSt.Render(boldRe.FindStringSubmatch(m)[1]) })
	s = codeRe.ReplaceAllStringFunc(s, func(m string) string { return codeSt.Render(codeRe.FindStringSubmatch(m)[1]) })
	return bulletRe.ReplaceAllString(s, "$1• ")
}
