package tui

import "testing"

func fp(f float64) *float64 { return &f }

// TestLevelBar pins the dBFS→bar mapping required by the TUI brief:
// -60 dBFS → empty, 0 dBFS → full, values beyond the range clamp,
// nil (no measurement yet) → empty.
func TestLevelBar(t *testing.T) {
	tests := []struct {
		name string
		dbfs *float64
		want string
	}{
		{"empty at -60", fp(-60), "░░░░░░"},
		{"one sixth at -50", fp(-50), "▓░░░░░"},
		{"half at -30", fp(-30), "▓▓▓░░░"},
		{"full at 0", fp(0), "▓▓▓▓▓▓"},
		{"clamped below -60", fp(-70), "░░░░░░"},
		{"clamped above 0", fp(10), "▓▓▓▓▓▓"},
		{"nil is empty", nil, "░░░░░░"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := levelBar(tt.dbfs, 6)
			if got != tt.want {
				t.Errorf("levelBar(%v, 6) = %q, want %q", deref(tt.dbfs), got, tt.want)
			}
		})
	}
}

func deref(f *float64) any {
	if f == nil {
		return nil
	}
	return *f
}
