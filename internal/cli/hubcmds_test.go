package cli

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const stateJSON = `{"peer_id":"p1","api":"http://127.0.0.1:9440/v1","pooled":"52000000000",
 "clan":{"id":"c","name":"night shift","seats":4,"founder":true},
 "members":[
  {"self":true,"online":true,"verified":true,"accel":"Apple M4 Max","member":{"handle":"mac","sharing":true,
    "hw":{"budget_bytes":"20000000000","accelerators":[{"name":"Apple M4 Max","api":"metal","mem_total":"51539607552"}]},
    "models":[{"state":"ready"},{"state":"downloading"}]}},
  {"online":false,"verified":true,"member":{"handle":"box","sharing":true,"hw":{"cpu":"Ryzen","budget_bytes":"1"}}}],
 "raid":{"model_name":"Qwen","state":"ready","tokens_per_sec":19.2,"placement":"layers","slots":1,"started_unix":"1","tokens_total":"23"},
 "raid_plan":[{"handle":"mac","layers":"0-39","bytes":8000000000}],
 "pro":{"email":"a@b.c","expires":1797000000,"seats":4}}`

func fakeHub(t *testing.T) *globals {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Origin") != "" {
			http.Error(w, "origin", 403)
			return
		}
		switch r.URL.Path {
		case "/api/state":
			w.Write([]byte(stateJSON))
		case "/api/clan/join":
			w.WriteHeader(400)
			w.Write([]byte(`{"error":"bad invite"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return &globals{out: &bytes.Buffer{}, hub: srv.URL}
}

func TestClanStatusOutput(t *testing.T) {
	g := fakeHub(t)
	s, _, err := g.hubClient().state()
	if err != nil {
		t.Fatal(err)
	}
	printClan(g, s)
	out := g.out.(*bytes.Buffer).String()
	for _, want := range []string{"night shift", "52.0 GB", "mac (you)", "online", "offline", "Apple M4 Max (metal)", "20.0 GB", "Ryzen (cpu)", "Qwen, ready, 19 tok/s"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestRaidAndLicenseOutput(t *testing.T) {
	g := fakeHub(t)
	s, _, _ := g.hubClient().state()
	printRaid(g, s)
	printLicense(g, s)
	out := g.out.(*bytes.Buffer).String()
	for _, want := range []string{"raid  Qwen, ready", "layers 0-39", "8.0 GB", "Pro active for a@b.c", "4 machines"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestHubErrors(t *testing.T) {
	g := fakeHub(t)
	if _, err := g.hubClient().call("POST", "/api/clan/join", map[string]string{"invite": "x"}); err == nil || err.Error() != "bad invite" {
		t.Errorf("want the hub's error text, got %v", err)
	}
	down := &globals{out: &bytes.Buffer{}, hub: "http://127.0.0.1:1"}
	_, _, err := down.hubClient().state()
	if err != errHubDown || !strings.Contains(err.Error(), "meshmog up") {
		t.Errorf("want the hint, got %v", err)
	}
}

func TestTierListOutput(t *testing.T) {
	tl := tierList{Ctx: 16384}
	tl.Fits = []fitView{
		{CatalogID: "a:Q4", Mode: "solo", Tier: "S", EstTPS: 57.2, Missing: []string{"p1"}},
		{CatalogID: "b:Q6", Mode: "clan", Tier: "A", EstTPS: 9.1, Have: []string{"p1"}, Missing: []string{"p2"}},
		{CatalogID: "c:Q8", Mode: "nofit", Short: 3_000_000_000},
	}
	tl.Fits[1].Shares = []struct {
		Handle string `json:"handle"`
	}{{"mac"}, {"box"}}
	g := &globals{out: &bytes.Buffer{}}
	printTierList(g, &tl, "p1", false)
	out := g.out.(*bytes.Buffer).String()
	for _, want := range []string{"fits on this machine alone", "~57 tok/s", "clan: mac + box", "yes, 1 need it", "needs 3.0 GB more", "c:Q8"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}
