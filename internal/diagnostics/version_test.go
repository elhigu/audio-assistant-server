package diagnostics

import (
	"runtime"
	"testing"
	"time"

	"audioserver/internal/events"
)

func TestCollect_UptimeFromStore(t *testing.T) {
	started := time.Date(2026, 12, 16, 10, 0, 0, 0, time.UTC)
	store := events.NewStore(50, 20, started)
	now := started.Add(time.Hour)
	v := Collect(store, now)
	if v.GoVersion != runtime.Version() {
		t.Errorf("go_version = %q, want %q", v.GoVersion, runtime.Version())
	}
	if v.GOOS != runtime.GOOS || v.GOArch != runtime.GOARCH {
		t.Errorf("goos/goarch = %q/%q, want %q/%q", v.GOOS, v.GOArch, runtime.GOOS, runtime.GOARCH)
	}
	if v.ServerStartedAt != events.FormatISO(started) {
		t.Errorf("server_started_at = %q, want %q", v.ServerStartedAt, events.FormatISO(started))
	}
	if v.UptimeSeconds != 3600 {
		t.Errorf("uptime_seconds = %v, want 3600", v.UptimeSeconds)
	}
}

func TestCollect_NilStore(t *testing.T) {
	v := Collect(nil, time.Now())
	if v.ServerStartedAt != "" || v.UptimeSeconds != 0 {
		t.Errorf("nil store: started=%q uptime=%v, want empty/0", v.ServerStartedAt, v.UptimeSeconds)
	}
}
