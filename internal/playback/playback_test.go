package playback

import (
	"context"
	"sync"
	"testing"
	"time"
)

// fakeSpeaker records the play order and can block a play to pin timing.
// Portaudio is NEVER touched in tests (the seam is the Speaker interface).
type fakeSpeaker struct {
	mu      sync.Mutex
	played  []string
	blockCh chan struct{} // non-nil: Play waits for a token before returning
	fail    map[string]error
}

func newFake() *fakeSpeaker {
	return &fakeSpeaker{fail: map[string]error{}}
}

func (f *fakeSpeaker) Open() error { return nil }
func (f *fakeSpeaker) Close()      {}

func (f *fakeSpeaker) Play(ctx context.Context, pcm []byte, rate int) error {
	if f.blockCh != nil {
		select {
		case <-f.blockCh:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if f.fail[string(pcm)] != nil {
		return f.fail[string(pcm)]
	}
	f.mu.Lock()
	f.played = append(f.played, string(pcm))
	f.mu.Unlock()
	return nil
}

func (f *fakeSpeaker) got() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.played...)
}

func waitEventually(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatal("condition not met within 2s")
}

func TestQueue_SerialOrder(t *testing.T) {
	sp := newFake()
	q := NewQueue(sp)
	q.Enqueue(Item{ID: "a", PCM: []byte("1")})
	q.Enqueue(Item{ID: "b", PCM: []byte("2")})
	q.Enqueue(Item{ID: "c", PCM: []byte("3")})
	waitEventually(t, func() bool { return len(sp.got()) == 3 })
	if err := q.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if got := sp.got(); len(got) != 3 || got[0] != "1" || got[1] != "2" || got[2] != "3" {
		t.Errorf("played = %v, want [1 2 3] in order", got)
	}
}

func TestQueue_SupersedeDropsQueuedSameKey(t *testing.T) {
	sp := newFake()
	sp.blockCh = make(chan struct{})
	var mu sync.Mutex
	var dropped []string
	q := NewQueue(sp, WithOnSuperseded(func(ids []string) {
		mu.Lock()
		dropped = append(dropped, ids...)
		mu.Unlock()
	}))
	q.Enqueue(Item{ID: "a", PCM: []byte("1"), SupersedeKey: "ex1"})
	// Wait until "a" is actually playing, then queue b then c under the
	// same key: b (queued, not started) must be dropped for c.
	waitEventually(t, func() bool { return q.Active() })
	time.Sleep(20 * time.Millisecond) // ensure b is queued before c arrives
	q.Enqueue(Item{ID: "b", PCM: []byte("2"), SupersedeKey: "ex1"})
	q.Enqueue(Item{ID: "c", PCM: []byte("3"), SupersedeKey: "ex1"})
	close(sp.blockCh)
	// Let the worker finish the surviving items before Stop drains.
	waitEventually(t, func() bool {
		got := sp.got()
		return len(got) == 2 && got[1] == "3"
	})
	if err := q.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(dropped) != 1 || dropped[0] != "b" {
		t.Errorf("dropped = %v, want [b]", dropped)
	}
	if got := sp.got(); len(got) != 2 || got[0] != "1" || got[1] != "3" {
		t.Errorf("played = %v, want [1 3] (b superseded)", got)
	}
}

func TestQueue_SupersedeClassKeepsSameGroupQueued(t *testing.T) {
	// Items sharing a NON-EMPTY SupersedeClass never drop each other: the
	// serial queue legitimately holds several chunks of one utterance
	// while an earlier chunk plays, and the utterance's own later enqueues
	// must not drop them. A different class under the same key still drops
	// the queued member (a newer group clears the older group's backlog).
	// Class-less items keep the plain same-key drop (pinned by
	// TestQueue_SupersedeDropsQueuedSameKey).
	for _, tc := range []struct {
		name        string
		newClass    string
		wantDropped bool
		wantPlayed  []string
	}{
		{"same_class_kept", "u1", false, []string{"0", "1", "2"}},
		{"other_class_dropped", "u2", true, []string{"0", "2"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sp := newFake()
			sp.blockCh = make(chan struct{})
			var mu sync.Mutex
			var dropped []string
			q := NewQueue(sp, WithOnSuperseded(func(ids []string) {
				mu.Lock()
				dropped = append(dropped, ids...)
				mu.Unlock()
			}))
			q.Enqueue(Item{ID: "holder", PCM: []byte("0")}) // occupies the (blocked) player
			q.Enqueue(Item{ID: "a", PCM: []byte("1"), SupersedeKey: "ex1", SupersedeClass: "u1"})
			time.Sleep(20 * time.Millisecond) // ensure "a" is queued before "b" arrives (same discipline as TestQueue_SupersedeDropsQueuedSameKey)
			q.Enqueue(Item{ID: "b", PCM: []byte("2"), SupersedeKey: "ex1", SupersedeClass: tc.newClass})
			close(sp.blockCh)
			waitEventually(t, func() bool { return len(sp.got()) == len(tc.wantPlayed) })
			if err := q.Stop(context.Background()); err != nil {
				t.Fatalf("Stop: %v", err)
			}
			mu.Lock()
			defer mu.Unlock()
			if got := sp.got(); len(got) != len(tc.wantPlayed) {
				t.Errorf("played = %v, want %v", got, tc.wantPlayed)
			} else {
				for i := range got {
					if got[i] != tc.wantPlayed[i] {
						t.Errorf("played = %v, want %v", got, tc.wantPlayed)
						break
					}
				}
			}
			if tc.wantDropped {
				if len(dropped) != 1 || dropped[0] != "a" {
					t.Errorf("dropped = %v, want [a]", dropped)
				}
			} else if len(dropped) != 0 {
				t.Errorf("dropped = %v, want none (same class keeps queued members)", dropped)
			}
		})
	}
}

func TestQueue_Active(t *testing.T) {
	sp := newFake()
	sp.blockCh = make(chan struct{}) // hold the item in Play so Active stays true
	q := NewQueue(sp)
	if q.Active() {
		t.Error("Active() = true on a fresh queue")
	}
	q.Enqueue(Item{ID: "a", PCM: []byte("1")})
	waitEventually(t, func() bool { return q.Active() })
	close(sp.blockCh)
	waitEventually(t, func() bool { return !q.Active() })
	if err := q.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if q.Active() {
		t.Error("Active() = true after Stop drained the queue")
	}
}

func TestQueue_PlayErrorReportsAndContinues(t *testing.T) {
	sp := newFake()
	sp.fail["boom"] = context.DeadlineExceeded
	var mu sync.Mutex
	var failed []string
	q := NewQueue(sp, WithOnFailed(func(id string, _ error) {
		mu.Lock()
		failed = append(failed, id)
		mu.Unlock()
	}))
	q.Enqueue(Item{ID: "bad", PCM: []byte("boom")})
	q.Enqueue(Item{ID: "good", PCM: []byte("ok")})
	// Let the worker finish both items before Stop drains the queue.
	waitEventually(t, func() bool {
		got := sp.got()
		return len(got) == 1 && got[0] == "ok"
	})
	if err := q.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	mu.Lock()
	if len(failed) != 1 || failed[0] != "bad" {
		t.Errorf("failed = %v, want [bad]", failed)
	}
	mu.Unlock()
	if got := sp.got(); len(got) != 1 || got[0] != "ok" {
		t.Errorf("played = %v, want [ok] (queue continues after a failed item)", got)
	}
}

// TestQueue_OnStartedFiresOnceBeforePlay pins the device-handoff callback:
// ONCE per item, BEFORE its Play (the fake blocks in Play, so nothing has
// been recorded yet when the first started: line lands) and played: after
// Play returns — started-before-played ordering per item.
func TestQueue_OnStartedFiresOnceBeforePlay(t *testing.T) {
	sp := newFake()
	sp.blockCh = make(chan struct{}) // hold the Play so the order is pinning
	var mu sync.Mutex
	var seq []string
	q := NewQueue(sp,
		WithOnStarted(func(id string) {
			mu.Lock()
			seq = append(seq, "started:"+id)
			mu.Unlock()
		}),
		WithOnPlayed(func(id string) {
			mu.Lock()
			seq = append(seq, "played:"+id)
			mu.Unlock()
		}),
	)
	q.Enqueue(Item{ID: "a", PCM: []byte("1")})
	q.Enqueue(Item{ID: "b", PCM: []byte("2")})
	waitEventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(seq) == 1 && seq[0] == "started:a"
	})
	if got := sp.got(); len(got) != 0 {
		t.Errorf("played = %v, want empty (a blocked in Play)", got)
	}
	close(sp.blockCh)
	waitEventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(seq) == 4
	})
	mu.Lock()
	defer mu.Unlock()
	want := []string{"started:a", "played:a", "started:b", "played:b"}
	for i := range want {
		if seq[i] != want[i] {
			t.Fatalf("seq = %v, want %v", seq, want)
		}
	}
}

// TestQueue_OnStartedSkipsDroppedItems: an item superseded before its Play
// never fires OnStarted — the callback describes audio actually handed to
// the device, not queue churn.
func TestQueue_OnStartedSkipsDroppedItems(t *testing.T) {
	sp := newFake()
	sp.blockCh = make(chan struct{})
	var mu sync.Mutex
	var started []string
	q := NewQueue(sp, WithOnStarted(func(id string) {
		mu.Lock()
		started = append(started, id)
		mu.Unlock()
	}))
	q.Enqueue(Item{ID: "a", PCM: []byte("1"), SupersedeKey: "ex1"})
	waitEventually(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(started) == 1 && started[0] == "a"
	})
	time.Sleep(20 * time.Millisecond) // ensure b is queued before c arrives (same discipline as TestQueue_SupersedeDropsQueuedSameKey)
	q.Enqueue(Item{ID: "b", PCM: []byte("2"), SupersedeKey: "ex1"})
	q.Enqueue(Item{ID: "c", PCM: []byte("3"), SupersedeKey: "ex1"})
	close(sp.blockCh)
	waitEventually(t, func() bool { return len(sp.got()) == 2 })
	if err := q.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(started) != 2 || started[0] != "a" || started[1] != "c" {
		t.Errorf("started = %v, want [a c] (b superseded before Play never started)", started)
	}
}

func TestQueue_StopCancelsInFlightAndDropsQueued(t *testing.T) {
	sp := newFake()
	sp.blockCh = make(chan struct{}) // first Play blocks forever
	q := NewQueue(sp)
	q.Enqueue(Item{ID: "a", PCM: []byte("1")})
	q.Enqueue(Item{ID: "b", PCM: []byte("2")})
	waitEventually(t, func() bool { return q.Active() })
	time.Sleep(20 * time.Millisecond)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := q.Stop(ctx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if got := sp.got(); len(got) != 0 {
		t.Errorf("played = %v, want empty (in-flight cancelled, queued dropped)", got)
	}
}

// TestResamplePCM16_IdenticalRatesIdentity pins the primary-path guarantee:
// resampling 44.1 kHz Supertonic output to SpeakerRate (44100) must return
// the input byte-for-byte — no interpolation, no aliasing.
func TestResamplePCM16_IdenticalRatesIdentity(t *testing.T) {
	pcm := make([]byte, 1000*2)
	for i := range pcm {
		pcm[i] = byte(i * 7)
	}
	got := ResamplePCM16(pcm, 44100, SpeakerRate)
	if &got[0] != &pcm[0] {
		t.Errorf("ResamplePCM16 at equal rates allocated a copy: got %d bytes elsewhere", len(got))
	}
	if len(got) != len(pcm) {
		t.Fatalf("len(got) = %d, want %d", len(got), len(pcm))
	}
	for i := range got {
		if got[i] != pcm[i] {
			t.Fatalf("byte %d: got %d, want %d", i, got[i], pcm[i])
		}
	}
}
