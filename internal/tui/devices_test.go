package tui

import (
	"strings"
	"testing"

	"audioserver/internal/config"
	"audioserver/internal/events"
)

// TestView_DeviceRows_ShowLabels pins the devices: metadata rendering: a
// known id shows "name · location" (or the name alone), an unknown id
// falls back to the raw id — never a crash, never an empty label.
func TestView_DeviceRows_ShowLabels(t *testing.T) {
	store := events.NewStore(16, 4, fixtureNow)
	store.UpdateDeviceStatus(events.DeviceStatus{DeviceID: "mic-local", SourceKind: "microphone", IngressOK: true})
	store.UpdateDeviceStatus(events.DeviceStatus{DeviceID: "udp-9", SourceKind: "udp", IngressOK: true})

	opts := Options{
		Store: store,
		Devices: map[string]config.DeviceConfig{
			"mic-local": {Name: "Kitchen sat", Location: "kitchen"},
		},
	}
	m := newModel(opts)
	rows := strings.Join(deviceLines(m.opts, m.snapshotWith(store)), "\n")
	if !strings.Contains(rows, "Kitchen sat · kitchen") {
		t.Errorf("device rows missing the label:\n%s", rows)
	}
	if !strings.Contains(rows, "udp-9") {
		t.Errorf("unknown device must fall back to the raw id:\n%s", rows)
	}
}

// snapshotWith refreshes the snapshot's devices from the store (the same
// field a tick would fill).
func (m Model) snapshotWith(s *events.Store) snapshot {
	snap := m.snap
	snap.devices = s.Devices()
	return snap
}
