package telemetry

import (
	"encoding/json"
	"sync"
	"testing"
	"time"
)

func TestNilRecorderSafety(t *testing.T) {
	var r *Recorder
	start := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)

	if rec := r.Begin("steer", "mic", start); rec != nil {
		t.Fatalf("Begin on nil recorder = %v, want nil", rec)
	}

	rec := &Record{Mode: "steer", StartedAt: start}
	// Every method must be a no-op (not panic) on a nil recorder.
	r.MarkFirstLocked(rec, start)
	r.MarkFirstSend(rec, start, 10)
	r.MarkOutput(rec, start)
	r.MarkFinalized(rec, start)
	r.Incr(rec, "runs")
	r.Finish(rec, "completed")

	if rec.FirstLockedMS != 0 || rec.Runs != 0 || rec.Outcome != "" {
		t.Fatalf("nil recorder mutated the record: %+v", rec)
	}

	snap := r.Snapshot()
	if snap.Records == nil || snap.Aggregates == nil {
		t.Fatalf("nil recorder Snapshot must return empty non-nil slices/maps, got %+v", snap)
	}
	if len(snap.Records) != 0 || len(snap.Aggregates) != 0 {
		t.Fatalf("nil recorder Snapshot not empty: %+v", snap)
	}
}

func TestTimingMath(t *testing.T) {
	r := NewRecorder()
	start := time.Date(2026, 12, 13, 10, 0, 0, 0, time.UTC)

	rec := r.Begin("batch", "mic", start)
	if rec == nil {
		t.Fatal("Begin returned nil")
	}
	if rec.Mode != "batch" || rec.Device != "mic" || !rec.StartedAt.Equal(start) {
		t.Fatalf("Begin did not pin mode/device/startedAt: %+v", rec)
	}
	if rec.FirstOutputMS != -1 || rec.TotalLatencyMS != -1 {
		t.Fatalf("fresh record must start with FirstOutputMS=-1, TotalLatencyMS=-1, got %+v", rec)
	}

	r.MarkFirstLocked(rec, start.Add(1500*time.Millisecond))
	if rec.FirstLockedMS != 1500 {
		t.Fatalf("FirstLockedMS = %d, want 1500", rec.FirstLockedMS)
	}
	// Second call is a no-op: the FIRST lock wins.
	r.MarkFirstLocked(rec, start.Add(9000*time.Millisecond))
	if rec.FirstLockedMS != 1500 {
		t.Fatalf("FirstLockedMS overwritten: %d, want 1500", rec.FirstLockedMS)
	}

	r.MarkFirstSend(rec, start.Add(2000*time.Millisecond), 42)
	if rec.FirstSendMS != 2000 {
		t.Fatalf("FirstSendMS = %d, want 2000", rec.FirstSendMS)
	}
	if rec.ApproxInputChars != 42 {
		t.Fatalf("ApproxInputChars = %d, want 42", rec.ApproxInputChars)
	}

	r.MarkFinalized(rec, start.Add(1000*time.Millisecond))
	r.MarkOutput(rec, start.Add(3500*time.Millisecond))
	if rec.FirstOutputMS != 3500 {
		t.Fatalf("FirstOutputMS = %d, want 3500", rec.FirstOutputMS)
	}
	if rec.TotalLatencyMS != 2500 {
		t.Fatalf("TotalLatencyMS = %d, want 2500 (3500-1000)", rec.TotalLatencyMS)
	}

	// Output before finalize (no finalized base yet) leaves TotalLatencyMS at -1.
	rec2 := r.Begin("steer", "mic", start)
	r.MarkOutput(rec2, start.Add(500*time.Millisecond))
	if rec2.TotalLatencyMS != -1 {
		t.Fatalf("TotalLatencyMS without finalized base = %d, want -1", rec2.TotalLatencyMS)
	}
	r.MarkFinalized(rec2, start.Add(700*time.Millisecond))
	if rec2.TotalLatencyMS != -1 {
		t.Fatalf("MarkFinalized after output must not invent latency: %d, want -1", rec2.TotalLatencyMS)
	}
}

func TestIncrFields(t *testing.T) {
	r := NewRecorder()
	rec := r.Begin("steer", "mic", time.Unix(0, 0).UTC())

	for _, tc := range []struct {
		field string
		get   func(*Record) int
	}{
		{"runs", func(x *Record) int { return x.Runs }},
		{"steers", func(x *Record) int { return x.Steers }},
		{"corrections", func(x *Record) int { return x.Corrections }},
		{"sends", func(x *Record) int { return x.Sends }},
		{"drops", func(x *Record) int { return x.Drops }},
	} {
		r.Incr(rec, tc.field)
		r.Incr(rec, tc.field)
		if got := tc.get(rec); got != 2 {
			t.Fatalf("field %q = %d, want 2", tc.field, got)
		}
	}

	// Unknown field is a no-op.
	before := *rec
	r.Incr(rec, "bogus")
	r.Incr(rec, "")
	if *rec != before {
		t.Fatalf("unknown Incr field mutated the record: %+v", rec)
	}
}

func TestRingCapEviction(t *testing.T) {
	r := NewRecorder()
	base := time.Unix(0, 0).UTC()
	for i := 0; i < RecordCap+50; i++ {
		rec := r.Begin("batch", "mic", base.Add(time.Duration(i)*time.Second))
		r.Finish(rec, "completed")
	}
	snap := r.Snapshot()
	if len(snap.Records) != RecordCap {
		t.Fatalf("ring holds %d records, want %d", len(snap.Records), RecordCap)
	}
	// Newest first: the first entry is the 250th finished record (i=249).
	if got := snap.Records[0].StartedAt; !got.Equal(base.Add(249 * time.Second)) {
		t.Fatalf("newest record StartedAt = %v, want %v", got, base.Add(249*time.Second))
	}
	// Oldest kept entry is i = 250-200 = 50.
	if got := snap.Records[RecordCap-1].StartedAt; !got.Equal(base.Add(50 * time.Second)) {
		t.Fatalf("oldest kept record StartedAt = %v, want %v", got, base.Add(50*time.Second))
	}
	// Aggregates come from ring contents only: 200 batch records.
	agg, ok := snap.Aggregates["batch"]
	if !ok || agg.Count != RecordCap {
		t.Fatalf("batch aggregate = %+v (ok=%v), want count %d", agg, ok, RecordCap)
	}
}

func TestAggregateMathPerMode(t *testing.T) {
	r := NewRecorder()
	base := time.Unix(0, 0).UTC()

	// batch: two finished records.
	rec1 := r.Begin("batch", "mic", base)
	rec1.TotalLatencyMS = 1000
	rec1.FirstOutputMS = 500
	rec1.Steers = 2
	rec1.ApproxInputChars = 10
	r.Finish(rec1, "completed")

	rec2 := r.Begin("batch", "mic", base)
	rec2.TotalLatencyMS = 3000
	rec2.FirstOutputMS = -1 // never output — excluded from MeanFirstOutputMS
	rec2.Steers = 4
	rec2.ApproxInputChars = 20
	r.Finish(rec2, "failed")

	// rec2b: never finalized — TotalLatencyMS stays -1 and must not skew the mean.
	rec2b := r.Begin("batch", "mic", base)
	rec2b.FirstOutputMS = 100
	rec2b.ApproxInputChars = 15 // keeps MeanApproxInputChars at 15 over 3 records
	r.Finish(rec2b, "failed")

	// steer: one record with no output.
	rec3 := r.Begin("steer", "mic", base)
	rec3.TotalLatencyMS = -1
	rec3.FirstOutputMS = -1
	r.Finish(rec3, "abandoned")

	snap := r.Snapshot()

	batch, ok := snap.Aggregates["batch"]
	if !ok {
		t.Fatal("missing batch aggregate")
	}
	if batch.Count != 3 {
		t.Fatalf("batch count = %d, want 3", batch.Count)
	}
	// MeanTotalLatencyMS averages only records with TotalLatencyMS >= 0:
	// (1000+3000)/2 = 2000; rec2b's -1 sentinel is excluded.
	if batch.MeanTotalLatencyMS != 2000 {
		t.Fatalf("batch MeanTotalLatencyMS = %v, want 2000", batch.MeanTotalLatencyMS)
	}
	// Only rec1 (500) and rec2b (100) have FirstOutputMS >= 0: mean = 300.
	if batch.MeanFirstOutputMS != 300 {
		t.Fatalf("batch MeanFirstOutputMS = %v, want 300", batch.MeanFirstOutputMS)
	}
	if batch.MeanSteers != 2 {
		t.Fatalf("batch MeanSteers = %v, want 2", batch.MeanSteers)
	}
	if batch.MeanApproxInputChars != 15 {
		t.Fatalf("batch MeanApproxInputChars = %v, want 15", batch.MeanApproxInputChars)
	}

	steer, ok := snap.Aggregates["steer"]
	if !ok {
		t.Fatal("missing steer aggregate")
	}
	// steer's only record never measured latency: mean stays 0, never the -1 sentinel.
	if steer.Count != 1 || steer.MeanFirstOutputMS != 0 || steer.MeanTotalLatencyMS != 0 {
		t.Fatalf("steer aggregate = %+v, want count 1 and MeanFirstOutputMS/MeanTotalLatencyMS 0", steer)
	}

	if len(snap.Aggregates) != 2 {
		t.Fatalf("aggregates keyed by seen modes only, got %d keys", len(snap.Aggregates))
	}
}

func TestSnapshotReturnsCopies(t *testing.T) {
	r := NewRecorder()
	rec := r.Begin("cumulative", "mic", time.Unix(0, 0).UTC())
	r.Finish(rec, "completed")

	snap := r.Snapshot()
	if len(snap.Records) != 1 {
		t.Fatalf("want 1 record, got %d", len(snap.Records))
	}
	snap.Records[0].Mode = "HACKED"
	snap.Records[0].Runs = 99
	snap.Aggregates["cumulative"] = ModeAggregate{Count: 99}

	fresh := r.Snapshot()
	if fresh.Records[0].Mode != "cumulative" || fresh.Records[0].Runs != 0 {
		t.Fatalf("mutating a returned snapshot affected the recorder: %+v", fresh.Records[0])
	}
	if fresh.Aggregates["cumulative"].Count != 1 {
		t.Fatalf("mutating returned aggregates affected the recorder: %+v", fresh.Aggregates)
	}
}

func TestFinishIdempotent(t *testing.T) {
	r := NewRecorder()
	rec := r.Begin("steer", "mic", time.Unix(0, 0).UTC())
	r.Incr(rec, "runs")

	r.Finish(rec, "completed")
	r.Finish(rec, "failed") // no-op
	r.Finish(rec, "abandoned")

	snap := r.Snapshot()
	if len(snap.Records) != 1 {
		t.Fatalf("ring has %d records, want 1", len(snap.Records))
	}
	if snap.Records[0].Outcome != "completed" {
		t.Fatalf("outcome = %q, want %q (first Finish wins)", snap.Records[0].Outcome, "completed")
	}
}

func TestSnapshotEmptyRecorderJSONShape(t *testing.T) {
	r := NewRecorder()
	b, err := json.Marshal(r.Snapshot())
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != `{"records":[],"aggregates":{}}` {
		t.Fatalf("empty snapshot JSON = %s, want {\"records\":[],\"aggregates\":{}}", b)
	}
}

func TestConcurrentMarkAndSnapshot(t *testing.T) {
	r := NewRecorder()
	base := time.Unix(0, 0).UTC()

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				rec := r.Begin("steer", "mic", base.Add(time.Duration(i)*time.Millisecond))
				r.MarkFirstLocked(rec, base.Add(time.Duration(i)*time.Millisecond))
				r.Incr(rec, "runs")
				r.Incr(rec, "sends")
				r.MarkFirstSend(rec, base, 10)
				r.MarkFinalized(rec, base)
				r.MarkOutput(rec, base.Add(time.Duration(i)*time.Millisecond))
				r.Finish(rec, "completed")
				_ = r.Snapshot()
			}
		}(g)
	}
	wg.Wait()

	snap := r.Snapshot()
	if len(snap.Records) != RecordCap {
		t.Fatalf("ring holds %d records, want %d", len(snap.Records), RecordCap)
	}
	agg := snap.Aggregates["steer"]
	if agg.Count != RecordCap {
		t.Fatalf("steer aggregate count = %d, want %d", agg.Count, RecordCap)
	}
}

// TestConcurrentSameRecord hammers one *Record from many goroutines:
// guard flags must never be read or written outside r.mu (-race clean).
func TestConcurrentSameRecord(t *testing.T) {
	r := NewRecorder()
	base := time.Unix(0, 0).UTC()
	rec := r.Begin("steer", "mic", base)

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				at := base.Add(time.Duration(i) * time.Millisecond)
				r.MarkFirstLocked(rec, at)
				r.MarkFirstSend(rec, at, i)
				r.MarkFinalized(rec, at)
				r.MarkOutput(rec, at)
				r.Incr(rec, "runs")
			}
		}(g)
	}
	wg.Wait()

	r.Finish(rec, "completed")
	snap := r.Snapshot()
	if len(snap.Records) != 1 {
		t.Fatalf("ring holds %d records, want 1", len(snap.Records))
	}
	got := snap.Records[0]
	if got.Outcome != "completed" || got.Runs != 800 {
		t.Fatalf("record = %+v, want outcome completed and 800 runs", got)
	}
	if got.FirstOutputMS < 0 || got.TotalLatencyMS < 0 {
		t.Fatalf("record never stamped output/finalize: %+v", got)
	}
}
