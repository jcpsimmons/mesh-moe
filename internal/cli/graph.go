package cli

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/spf13/cobra"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func newGraph(g *globals) *cobra.Command {
	var once bool
	var width, height int
	cmd := &cobra.Command{
		Use:     "aura",
		Aliases: []string{"graph"},
		Short:   "Live swarm aura graph: peers, GPUs, layer placement, and animated traffic",
		Long: `aura (alias: graph) draws the swarm as a live terminal diagram for pure aura
farming: every node with its GPU, what it holds, VRAM bar, animated tunnel
packets (rates, RTT, RPC frames), per-layer ownership, and a traffic sparkline.
q or ctrl-c quits.

--once prints a single frame and exits (for logs and non-interactive shells).`,
		RunE: func(*cobra.Command, []string) error {
			cl, closeFn, err := g.control()
			if err != nil {
				return err
			}
			defer closeFn()
			if once {
				ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
				defer cancel()
				t, err := cl.Topology(ctx, &mogv1.TopologyRequest{})
				if err != nil {
					return daemonHint(err, g.cfg.Node.ControlAddr)
				}
				if g.jsonOut {
					return g.printJSON(t)
				}
				m := &graphModel{topo: t, w: width, h: height}
				for _, e := range t.GetEdges() {
					m.hist = append(m.hist, e.GetTxBps()+e.GetRxBps())
				}
				fmt.Fprintln(g.out, m.render())
				return nil
			}
			p := tea.NewProgram(&graphModel{cl: cl, addr: g.cfg.Node.ControlAddr}, tea.WithAltScreen())
			_, err = p.Run()
			return err
		},
	}
	cmd.Flags().BoolVar(&once, "once", false, "print one frame and exit")
	cmd.Flags().IntVar(&width, "width", 110, "--once: frame width")
	cmd.Flags().IntVar(&height, "height", 0, "--once: frame height (0 = fit)")
	return cmd
}

type topoMsg struct {
	t   *mogv1.TopologyResponse
	err error
}
type frameMsg time.Time

type graphModel struct {
	cl    mogv1.LocalControlServiceClient
	addr  string
	topo  *mogv1.TopologyResponse
	err   error
	w, h  int
	phase float64
	hist  []float64 // total bytes/s, newest last
	pos   map[string]float64
	// embedded: drawn above the chat panel (no footer, fit height)
	embedded bool
}

func (m *graphModel) Init() tea.Cmd { return tea.Batch(m.fetch(), frame()) }

func frame() tea.Cmd {
	return tea.Tick(80*time.Millisecond, func(t time.Time) tea.Msg { return frameMsg(t) })
}

func (m *graphModel) fetch() tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		t, err := m.cl.Topology(ctx, &mogv1.TopologyRequest{})
		return topoMsg{t, err}
	}
}

func (m *graphModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.KeyMsg:
		switch msg.String() {
		case "q", "ctrl+c", "esc":
			return m, tea.Quit
		}
	case tea.WindowSizeMsg:
		m.w, m.h = msg.Width, msg.Height
	case topoMsg:
		m.topo, m.err = msg.t, msg.err
		if msg.t != nil {
			var tot float64
			for _, e := range msg.t.GetEdges() {
				tot += e.GetTxBps() + e.GetRxBps()
			}
			m.hist = append(m.hist, tot)
			if len(m.hist) > 400 {
				m.hist = m.hist[len(m.hist)-400:]
			}
		}
		return m, tea.Tick(300*time.Millisecond, func(time.Time) tea.Msg { return m.fetch()() })
	case frameMsg:
		m.phase += 1
		return m, frame()
	}
	return m, nil
}

func (m *graphModel) View() string {
	if m.err != nil && m.topo == nil {
		return fmt.Sprintf("\n  %v\n  (daemon cooked or not running; start it with `meshmog maxx`; control addr %s)\n\n  q to quit\n", m.err, m.addr)
	}
	if m.topo == nil {
		return "\n  connecting…"
	}
	return m.render()
}

// ---- drawing ---------------------------------------------------------------

var palette = []string{"#5FD7FF", "#FF875F", "#AFD75F", "#D787FF", "#FFD75F", "#5FFFAF"}

type cell struct {
	r     rune
	color string
	bold  bool
	dim   bool
}

type canvas struct {
	w, h  int
	cells [][]cell
}

func newCanvas(w, h int) *canvas {
	c := &canvas{w: w, h: h, cells: make([][]cell, h)}
	for y := range c.cells {
		c.cells[y] = make([]cell, w)
		for x := range c.cells[y] {
			c.cells[y][x] = cell{r: ' '}
		}
	}
	return c
}

func (c *canvas) set(x, y int, r rune, color string, bold, dim bool) {
	if x < 0 || y < 0 || x >= c.w || y >= c.h {
		return
	}
	if r < 0x20 || r == 0x7f || (r >= 0x80 && r <= 0x9f) {
		r = ' '
	}
	c.cells[y][x] = cell{r, color, bold, dim}
}

func (c *canvas) text(x, y int, s, color string, bold, dim bool) {
	for _, r := range s {
		c.set(x, y, r, color, bold, dim)
		x++
	}
}

func (c *canvas) box(x, y, w, h int, color string) {
	for i := 1; i < w-1; i++ {
		c.set(x+i, y, '─', color, false, false)
		c.set(x+i, y+h-1, '─', color, false, false)
	}
	for j := 1; j < h-1; j++ {
		c.set(x, y+j, '│', color, false, false)
		c.set(x+w-1, y+j, '│', color, false, false)
	}
	c.set(x, y, '╭', color, false, false)
	c.set(x+w-1, y, '╮', color, false, false)
	c.set(x, y+h-1, '╰', color, false, false)
	c.set(x+w-1, y+h-1, '╯', color, false, false)
}

func (c *canvas) String() string {
	var b strings.Builder
	for y, row := range c.cells {
		x := 0
		for x < len(row) {
			st := row[x]
			j := x
			var run strings.Builder
			for j < len(row) && row[j].color == st.color && row[j].bold == st.bold && row[j].dim == st.dim {
				run.WriteRune(row[j].r)
				j++
			}
			s := lipgloss.NewStyle().Bold(st.bold).Faint(st.dim)
			if st.color != "" {
				s = s.Foreground(lipgloss.Color(st.color))
			}
			b.WriteString(s.Render(run.String()))
			x = j
		}
		if y < len(c.cells)-1 {
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func fit(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	if n <= 1 {
		return string(r[:n])
	}
	return string(r[:n-1]) + "…"
}

func rate(bps float64) string {
	switch {
	case bps >= 1<<20:
		return fmt.Sprintf("%.1f MB/s", bps/(1<<20))
	case bps >= 1<<10:
		return fmt.Sprintf("%.0f KB/s", bps/(1<<10))
	default:
		return fmt.Sprintf("%.0f B/s", bps)
	}
}

func gb(b uint64) string { return fmt.Sprintf("%.1f", float64(b)/(1<<30)) }

func bar(frac float64, n int) string {
	frac = math.Max(0, math.Min(1, frac))
	full := int(math.Round(frac * float64(n)))
	return strings.Repeat("█", full) + strings.Repeat("░", n-full)
}

func spark(vals []float64, n int) string {
	if len(vals) > n {
		vals = vals[len(vals)-n:]
	}
	const ticks = "▁▂▃▄▅▆▇█"
	tr := []rune(ticks)
	mx := 1.0
	for _, v := range vals {
		mx = math.Max(mx, v)
	}
	var b strings.Builder
	for i := 0; i < n-len(vals); i++ {
		b.WriteRune(tr[0]) // flat baseline so the strip always spans the row
	}
	for _, v := range vals {
		i := int(math.Round(v / mx * float64(len(tr)-1)))
		if v > 0 && i == 0 {
			i = 1
		}
		b.WriteRune(tr[i])
	}
	return b.String()
}

func (m *graphModel) render() string {
	t := m.topo
	w := m.w
	if w <= 0 {
		w = 110
	}
	w = max(w, 72)
	nodes := t.GetNodes()
	var self *mogv1.TopologyNode
	var peers []*mogv1.TopologyNode
	for _, n := range nodes {
		if n.GetSelf() {
			self = n
		} else {
			peers = append(peers, n)
		}
	}
	color := map[string]string{}
	for i, n := range nodes {
		color[n.GetPeerId()] = palette[i%len(palette)]
	}
	edges := map[string]*mogv1.TopologyEdge{}
	for _, e := range t.GetEdges() {
		edges[e.GetTo()] = e
	}

	const boxH = 7
	boxW := max(28, min(48, (w-46)/2))
	graphH := max(boxH, len(peers)*(boxH+1)-1)
	header := 3
	footer := 9
	h := header + graphH + footer
	if m.h > h {
		h = m.h
	}
	c := newCanvas(w, h)

	// header
	st := t.GetState()
	stColor := map[string]string{"ready": "#AFD75F", "generating": "#5FFFAF", "error": "#FF5F5F"}[st]
	if stColor == "" {
		stColor = "#FFD75F"
	}
	c.text(1, 0, "meshmog", "#FFFFFF", true, false)
	c.text(9, 0, fit(fmt.Sprintf("· %s · %s backend · placement %s", t.GetModel(), t.GetBackend(), orDash(t.GetPlacement())), w-29), "", false, true)
	c.text(w-len(st)-3, 0, "● "+st, stColor, true, false)
	if d := strings.SplitN(t.GetStateDetail(), "\n", 2)[0]; d != "" {
		c.text(3, 1, fit(d, w-4), stColor, false, true)
	}

	nodeBox := func(n *mogv1.TopologyNode, x, y int) {
		col := color[n.GetPeerId()]
		if !n.GetOnline() {
			col = "#666666"
		}
		c.box(x, y, boxW, boxH, col)
		name := orDash(n.GetName())
		if n.GetSelf() {
			name += " (you)"
		}
		dot := "●"
		if !n.GetOnline() {
			dot = "○"
		}
		c.text(x+2, y+1, fit(dot+" "+name, boxW-4), col, true, false)
		gpuLine := strings.TrimPrefix(strings.TrimPrefix(n.GetGpu(), "NVIDIA "), "GeForce ")
		if n.GetApi() != "" {
			gpuLine += " · " + strings.ToUpper(n.GetApi())
		}
		c.text(x+2, y+2, fit(gpuLine, boxW-4), "", false, false)
		c.text(x+2, y+3, fit(orDash(n.GetHolds()), boxW-4), col, false, false)
		if n.GetVramTotal() > 0 {
			frac := float64(n.GetVramUsed()) / float64(n.GetVramTotal())
			lbl := fmt.Sprintf(" %s/%s GB", gb(n.GetVramUsed()), gb(n.GetVramTotal()))
			bw := max(4, boxW-4-len(lbl)-5)
			c.text(x+2, y+4, "VRAM ", "", false, true)
			c.text(x+7, y+4, bar(frac, bw), col, false, false)
			c.text(x+7+bw, y+4, lbl, "", false, true)
		}
		meta := n.GetRole()
		if !n.GetSelf() && n.GetRttMs() > 0 {
			meta += fmt.Sprintf(" · rtt %.0f ms", n.GetRttMs())
		}
		c.text(x+2, y+5, fit(meta+" · "+short(n.GetPeerId()), boxW-4), "", false, true)
	}

	// self, centred vertically; peers stacked on the right
	selfY := header + (graphH-boxH)/2
	if self != nil {
		nodeBox(self, 1, selfY)
	}
	px := w - boxW - 1
	sx := 1 + boxW // first column right of self box
	midX := sx + (px-sx)/2
	if m.pos == nil {
		m.pos = map[string]float64{}
	}
	for i, p := range peers {
		py := header + i*(boxH+1)
		if len(peers) == 1 {
			py = selfY
		}
		nodeBox(p, px, py)
		// path: self right-mid -> midX -> peer row -> peer left-mid
		y0, y1 := selfY+boxH/2, py+boxH/2
		var path [][2]int
		for x := sx; x <= midX; x++ {
			path = append(path, [2]int{x, y0})
		}
		step := 1
		if y1 < y0 {
			step = -1
		}
		for y := y0 + step; y != y1+step && y0 != y1; y += step {
			path = append(path, [2]int{midX, y})
		}
		for x := midX + 1; x < px; x++ {
			path = append(path, [2]int{x, y1})
		}
		e := edges[p.GetPeerId()]
		active := e != nil && (e.GetTxBps()+e.GetRxBps()) > 64
		lineCol := "#4E4E4E"
		if e != nil {
			lineCol = "#6C6C6C"
		}
		live := active && t.GetState() == "generating"
		if live {
			lineCol = "#D0D0D0"
		}
		for k, pt := range path {
			r := '─'
			if k > 0 && k < len(path)-1 {
				prev, next := path[k-1], path[k+1]
				switch {
				case prev[1] == next[1]:
					r = '─'
				case prev[0] == next[0]:
					r = '│'
				case prev[0] < pt[0] && next[1] > pt[1], next[0] < pt[0] && prev[1] > pt[1]:
					r = '╮'
				case prev[0] < pt[0] && next[1] < pt[1], next[0] < pt[0] && prev[1] < pt[1]:
					r = '╯'
				case prev[1] < pt[1] && next[0] > pt[0], next[1] < pt[1] && prev[0] > pt[0]:
					r = '╰'
				default:
					r = '╭'
				}
			}
			c.set(pt[0], pt[1], r, lineCol, false, !active)
		}
		c.set(px-1, y1, '▶', lineCol, false, !active)
		if e != nil {
			// animated packets: tx flows toward the peer, rx back
			L := float64(len(path))
			speed := func(bps float64) float64 {
				if bps < 64 {
					return 0
				}
				return math.Min(3, 0.25+math.Log10(bps)/3)
			}
			key := p.GetPeerId()
			m.pos[key+"tx"] += speed(e.GetTxBps())
			m.pos[key+"rx"] += speed(e.GetRxBps())
			const gap = 6.0
			if e.GetTxBps() > 64 {
				for k := math.Mod(m.pos[key+"tx"], gap); k < L; k += gap {
					pt := path[int(k)]
					c.set(pt[0], pt[1], '●', color[self.GetPeerId()], true, false)
				}
			}
			if e.GetRxBps() > 64 {
				for k := math.Mod(m.pos[key+"rx"], gap); k < L; k += gap {
					pt := path[len(path)-1-int(k)]
					c.set(pt[0], pt[1], '◆', color[key], true, false)
				}
			}
			ly := y1 - 1
			if ly <= header {
				ly = y1 + 1
			}
			lx := midX + 2
			if len(peers) == 1 {
				lx = sx + 3
			}
			lbl1 := fmt.Sprintf("→ %s  ← %s", rate(e.GetTxBps()), rate(e.GetRxBps()))
			lbl2 := fmt.Sprintf("%s ↑ · %s ↓ · %d frames", human(e.GetTxBytes()), human(e.GetRxBytes()), e.GetFrames())
			if live {
				lbl1 = "● live  " + lbl1
			}
			c.text(lx, ly, fit(lbl1, px-lx-1), map[bool]string{true: "#5FFFAF", false: "#FFFFFF"}[live], true, false)
			c.text(lx, y1+1, fit(lbl2, px-lx-1), "", false, true)
			if e.GetRttMs() > 0 {
				c.text(lx, y1+2, fit(fmt.Sprintf("rtt %.0f ms · mTLS tunnel · %d conn", e.GetRttMs(), e.GetConns()), px-lx-1), "", false, true)
			}
		}
	}
	if len(peers) == 0 {
		c.text(sx+4, selfY+boxH/2, "no peers yet (gossip refresh every few seconds)", "", false, true)
	}

	// layer map
	y := header + graphH + 1
	if n := len(t.GetLayerOwner()); n > 0 {
		lbl := "experts per layer"
		if t.GetPlacement() == "layers" {
			lbl = "layers"
		}
		c.text(1, y, lbl, "", false, true)
		cw := max(1, min(2, (w-22)/n))
		x0 := 20
		for i, o := range t.GetLayerOwner() {
			for k := 0; k < cw; k++ {
				c.set(x0+i*cw+k, y, '█', color[o], false, false)
			}
		}
		c.text(x0, y+1, "0", "", false, true)
		end := fmt.Sprint(n - 1)
		c.text(x0+n*cw-len(end), y+1, end, "", false, true)
		lx := x0 + 3
		for _, nd := range nodes {
			s := "■ " + orDash(nd.GetName())
			c.text(lx, y+1, s, color[nd.GetPeerId()], false, false)
			lx += len([]rune(s)) + 2
		}
		y += 3
	}
	// stats + sparkline
	if t.GetTokensPerSec() > 0 {
		c.text(1, y, fmt.Sprintf("last generation  %.1f tok/s · prompt %.0f tok/s · %d tokens total",
			t.GetTokensPerSec(), t.GetPromptPerSec(), t.GetTokensTotal()), "#FFFFFF", false, false)
	} else {
		hint := "— (run `meshmog mog -p ...` in another pane, or use `meshmog chat`)"
		if m.embedded {
			hint = "— (type a prompt below)"
		}
		c.text(1, y, "last generation  "+hint, "", false, true)
	}
	y++
	var cur float64
	if len(m.hist) > 0 {
		cur = m.hist[len(m.hist)-1]
	}
	c.text(1, y, "traffic", "", false, true)
	c.text(20, y, spark(m.hist, w-36), "#5FD7FF", false, false)
	c.text(w-15, y, rate(cur), "#FFFFFF", false, false)
	if m.embedded {
		c.cells = c.cells[:min(len(c.cells), y+1)]
		return c.String()
	}
	y += 2
	if m.cl != nil {
		c.text(1, y, "q quit · ● requests to peers · ◆ results back", "", false, true)
	}
	if m.h <= 0 {
		c.cells = c.cells[:min(len(c.cells), y+1)]
	}
	return c.String()
}

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}

func short(id string) string {
	if len(id) > 10 {
		return id[:10]
	}
	return id
}
