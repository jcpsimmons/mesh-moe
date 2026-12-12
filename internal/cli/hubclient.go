package cli

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"
)

const defaultHub = "http://127.0.0.1:9440"

var errHubDown = errors.New("hub is not running. Start it with: meshmog up")

// hubClient talks to the local hub's JSON API. It sends no Origin header,
// which is what the hub's guard expects from a non-browser client.
type hubClient struct {
	base string
	http *http.Client
}

func (g *globals) hubClient() *hubClient {
	base := strings.TrimRight(g.hub, "/")
	if base == "" {
		base = defaultHub
	}
	if !strings.Contains(base, "://") {
		base = "http://" + base
	}
	return &hubClient{base: base, http: &http.Client{Timeout: 30 * time.Second}}
}

// addHubFlag adds --hub to a command group.
func addHubFlag(g *globals, cmd *cobra.Command) {
	cmd.PersistentFlags().StringVar(&g.hub, "hub", defaultHub, "address of the running hub (meshmog up)")
}

// call sends one request and returns the raw JSON body. A nil body on POST
// sends an empty object.
func (c *hubClient) call(method, path string, in any) (json.RawMessage, error) {
	var rd io.Reader
	if method == http.MethodPost {
		b := []byte("{}")
		if in != nil {
			var err error
			if b, err = json.Marshal(in); err != nil {
				return nil, err
			}
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, c.base+path, rd)
	if err != nil {
		return nil, err
	}
	if rd != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		if isConnRefused(err) {
			return nil, errHubDown
		}
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode/100 != 2 {
		var e struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(b, &e) == nil && e.Error != "" {
			return nil, errors.New(e.Error)
		}
		return nil, fmt.Errorf("hub: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	return b, nil
}

func isConnRefused(err error) bool {
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	var oe *net.OpError
	return errors.As(err, &oe) && oe.Op == "dial" && !oe.Timeout()
}

// u64 reads a proto-JSON uint64, which arrives as a string.
type u64 uint64

func (u *u64) UnmarshalJSON(b []byte) error {
	s := strings.Trim(string(b), `"`)
	if s == "" || s == "null" {
		*u = 0
		return nil
	}
	if n, err := strconv.ParseUint(s, 10, 64); err == nil {
		*u = u64(n)
		return nil
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return err
	}
	*u = u64(f)
	return nil
}

type raidView struct {
	Name         string   `json:"model_name"`
	Fingerprint  string   `json:"model_fingerprint"`
	State        string   `json:"state"`
	Detail       string   `json:"detail"`
	TokensPerSec float64  `json:"tokens_per_sec"`
	PromptPerSec float64  `json:"prompt_per_sec"`
	Members      []string `json:"members"`
	Placement    string   `json:"placement"`
	StartedUnix  u64      `json:"started_unix"`
	TokensTotal  u64      `json:"tokens_total"`
	Slots        int      `json:"slots"`
	Queue        int      `json:"queue"`
}

type hwView struct {
	CPU          string `json:"cpu"`
	Cores        int    `json:"cores"`
	RAMBytes     u64    `json:"ram_bytes"`
	BudgetBytes  u64    `json:"budget_bytes"`
	Engine       string `json:"engine"`
	Accelerators []struct {
		Name     string `json:"name"`
		API      string `json:"api"`
		MemTotal u64    `json:"mem_total"`
	} `json:"accelerators"`
}

type modelRefView struct {
	Name  string  `json:"name"`
	File  string  `json:"file"`
	State string  `json:"state"`
	Prog  float64 `json:"progress"`
}

type memberRow struct {
	Member struct {
		PeerID  string         `json:"peer_id"`
		Handle  string         `json:"handle"`
		Sharing bool           `json:"sharing"`
		HW      hwView         `json:"hw"`
		Models  []modelRefView `json:"models"`
		Raid    *raidView      `json:"raid"`
	} `json:"member"`
	Self     bool    `json:"self"`
	Online   bool    `json:"online"`
	Verified bool    `json:"verified"`
	RTTms    float64 `json:"rtt_ms"`
	Accel    string  `json:"accel"`
	API      string  `json:"api"`
}

type downloadView struct {
	CatalogID string  `json:"catalog_id"`
	File      string  `json:"file"`
	Bytes     u64     `json:"bytes"`
	Done      u64     `json:"done"`
	BPS       float64 `json:"bps"`
	State     string  `json:"state"`
	Error     string  `json:"error"`
}

type stateView struct {
	Version  string `json:"version"`
	PeerID   string `json:"peer_id"`
	Settings struct {
		Handle   string  `json:"handle"`
		Sharing  bool    `json:"sharing"`
		BudgetGB float64 `json:"budget_gb"`
		CtxSize  int     `json:"ctx_size"`
	} `json:"settings"`
	Engine   string `json:"engine"`
	LlamaBin string `json:"llama_bin"`
	ModelDir string `json:"model_dir"`
	Clan     *struct {
		ID       string `json:"id"`
		Name     string `json:"name"`
		Seats    int    `json:"seats"`
		Founder  bool   `json:"founder"`
		Mismatch bool   `json:"engine_mismatch"`
	} `json:"clan"`
	Members  []memberRow `json:"members"`
	Pooled   u64         `json:"pooled"`
	Raid     *raidView   `json:"raid"`
	RaidPlan []struct {
		Handle string `json:"handle"`
		Layers string `json:"layers"`
		Bytes  u64    `json:"bytes"`
	} `json:"raid_plan"`
	Remote *struct {
		Handle string   `json:"handle"`
		Raid   raidView `json:"raid"`
	} `json:"remote_raid"`
	Downloads []downloadView `json:"downloads"`
	Pro       *struct {
		Email   string `json:"email"`
		Expires int64  `json:"expires"`
		Seats   int    `json:"seats"`
	} `json:"pro"`
	API string `json:"api"`
}

func (c *hubClient) state() (*stateView, json.RawMessage, error) {
	b, err := c.call("GET", "/api/state", nil)
	if err != nil {
		return nil, nil, err
	}
	var s stateView
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, nil, fmt.Errorf("unexpected reply from hub: %w", err)
	}
	return &s, b, nil
}
