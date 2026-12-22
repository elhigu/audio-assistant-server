package diagnostics

import (
	"runtime"
	"runtime/debug"
	"time"

	"audioserver/internal/events"
)

// Versions is the build/runtime identity block of a diagnostics bundle
// (versions.json): toolchain, module, VCS stamp of the running binary,
// and the server's start/uptime.
type Versions struct {
	GoVersion       string  `json:"go_version"`
	GOOS            string  `json:"goos"`
	GOArch          string  `json:"goarch"`
	Module          string  `json:"module"`
	ModuleVersion   string  `json:"module_version"`
	VCSRevision     string  `json:"vcs_revision"`
	VCSModified     bool    `json:"vcs_modified"`
	ServerStartedAt string  `json:"server_started_at"`
	UptimeSeconds   float64 `json:"uptime_seconds"`
}

// Collect reads the build info of the running binary (runtime/debug's
// embedded VCS settings) and pairs it with the store's start time and the
// given clock. A nil store yields empty start/uptime fields.
func Collect(store *events.Store, now time.Time) Versions {
	v := Versions{
		GoVersion: runtime.Version(),
		GOOS:      runtime.GOOS,
		GOArch:    runtime.GOARCH,
	}
	if info, ok := debug.ReadBuildInfo(); ok {
		v.Module = info.Main.Path
		v.ModuleVersion = info.Main.Version
		for _, s := range info.Settings {
			switch s.Key {
			case "vcs.revision":
				v.VCSRevision = s.Value
			case "vcs.modified":
				v.VCSModified = s.Value == "true"
			}
		}
	}
	if store != nil {
		v.ServerStartedAt = events.FormatISO(store.StartedAt)
		if !store.StartedAt.IsZero() {
			v.UptimeSeconds = now.Sub(store.StartedAt).Seconds()
		}
	}
	return v
}
