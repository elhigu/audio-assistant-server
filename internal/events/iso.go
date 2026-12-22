package events

import (
	"fmt"
	"time"
)

// FormatISO renders t the way the Python oracle's datetime.isoformat()
// renders its naive local datetimes: "2006-01-02T15:04:05" with a
// ".%06d" microsecond fraction ONLY when non-zero, and never a UTC
// offset. Sub-microsecond precision is truncated, matching Python's
// microsecond resolution.
//
// Callers pass local wall-clock times (the Python oracle's datetimes were
// always naive-local); the stored wall-clock fields are formatted as-is.
func FormatISO(t time.Time) string {
	base := t.Format("2006-01-02T15:04:05")
	if us := t.Nanosecond() / 1000; us != 0 {
		return fmt.Sprintf("%s.%06d", base, us)
	}
	return base
}
