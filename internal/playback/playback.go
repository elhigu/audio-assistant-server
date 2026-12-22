// Package playback is the speak-back output path: a Speaker (the local
// portaudio output device, behind an interface so tests never touch
// hardware) and a serial Queue with same-key supersede. The queue plays at
// most ONE item at a time — two replies close together serialize: the first
// plays (or is cleanly superseded), audio never interleaves. Active() feeds
// the half-duplex gate; SupersedeKey is the exchange id, and SupersedeClass
// keeps one logical group's members (an utterance's chunks) from dropping
// each other while a newer group's enqueue still drops the older group's
// whole queued backlog.
package playback

import (
	"context"
	"encoding/binary"
	"errors"
	"sync"
)

// Speaker is the output surface the queue plays through. Open/Close bound
// the device lifetime (production: portaudio, build-tag guarded; tests:
// fakes). Play blocks until the audio has been handed to the device and
// returns ctx.Err() when the context is cancelled mid-play.
type Speaker interface {
	Open() error
	Close()
	Play(ctx context.Context, pcm []byte, sampleRate int) error
}

// Item is one queued playback. SupersedeKey groups items that replace each
// other: enqueueing an item drops older QUEUED (not yet playing) items with
// the same key — unless they share a non-empty SupersedeClass, which marks
// items of ONE logical group (an utterance's chunks) that must never drop
// each other. ID is the exchange id (event/report identity); Text is the
// spoken text for events; DeviceID the source device.
type Item struct {
	ID           string
	DeviceID     string
	Text         string
	PCM          []byte
	Rate         int
	SupersedeKey string
	// SupersedeClass identifies the logical group inside a SupersedeKey
	// (speakback: one utterance). Two items with the SAME non-empty class
	// never drop each other — a group's own later enqueues cannot drop its
	// earlier QUEUED members (the serial queue legitimately holds several
	// of one utterance while an earlier chunk plays) — while any other
	// same-key pair still drops: a newer group's enqueue clears the older
	// group's whole backlog. Empty classes keep the plain same-key drop.
	SupersedeClass string
}

// Options are functional tweaks for NewQueue.
type Options struct {
	// OnSuperseded reports the IDs of items dropped by supersede (and of
	// items still queued when Stop drains).
	OnSuperseded func(ids []string)
	// OnFailed reports the ID of an item whose Play returned an error (the
	// queue continues with the next item).
	OnFailed func(id string, err error)
	// OnPlayed reports the ID of an item played to completion.
	OnPlayed func(id string)
	// OnStarted reports the ID of an item at the moment its audio is handed
	// to the output device — fired immediately BEFORE Play (which pushes the
	// samples to the device and blocks until consumed), so the callback is
	// within milliseconds of the first sample on the wire. Fires exactly
	// once per ATTEMPTED item, never for dropped/superseded ones (a failed
	// Play still counts as attempted).
	OnStarted func(id string)
}

// Option configures a Queue via NewQueue.
type Option func(*Options)

// WithOnSuperseded sets the superseded/dropped report callback.
func WithOnSuperseded(f func(ids []string)) Option {
	return func(o *Options) { o.OnSuperseded = f }
}

// WithOnFailed sets the play-failure report callback.
func WithOnFailed(f func(id string, err error)) Option {
	return func(o *Options) { o.OnFailed = f }
}

// WithOnPlayed sets the played-to-completion report callback.
func WithOnPlayed(f func(id string)) Option {
	return func(o *Options) { o.OnPlayed = f }
}

// WithOnStarted sets the device-handoff report callback.
func WithOnStarted(f func(id string)) Option {
	return func(o *Options) { o.OnStarted = f }
}

// Queue serializes playback through one Speaker. A worker goroutine started
// by NewQueue plays items FIFO; Enqueue never blocks. Stop cancels the
// in-flight Play, drops queued items, and joins the worker.
type Queue struct {
	sp Speaker
	o  Options

	ctx    context.Context
	cancel context.CancelFunc

	mu      sync.Mutex
	pending []Item
	playing bool

	wake chan struct{}
	done chan struct{}
}

// NewQueue starts the serial worker. The caller owns the Speaker's
// Open/Close lifetime.
func NewQueue(sp Speaker, opts ...Option) *Queue {
	o := Options{}
	for _, opt := range opts {
		opt(&o)
	}
	ctx, cancel := context.WithCancel(context.Background())
	q := &Queue{
		sp:     sp,
		o:      o,
		ctx:    ctx,
		cancel: cancel,
		wake:   make(chan struct{}, 1),
		done:   make(chan struct{}),
	}
	go q.run()
	return q
}

// Enqueue adds an item. Items already QUEUED (not currently playing) with
// the same non-empty SupersedeKey are dropped and reported via OnSuperseded
// — except items sharing the item's non-empty SupersedeClass (one logical
// group never drops its own members; see Item.SupersedeClass).
func (q *Queue) Enqueue(item Item) {
	q.mu.Lock()
	var dropped []string
	if item.SupersedeKey != "" {
		kept := q.pending[:0]
		for _, p := range q.pending {
			sameGroup := p.SupersedeClass != "" && p.SupersedeClass == item.SupersedeClass
			if p.SupersedeKey == item.SupersedeKey && !sameGroup {
				dropped = append(dropped, p.ID)
				continue
			}
			kept = append(kept, p)
		}
		q.pending = kept
	}
	q.pending = append(q.pending, item)
	q.mu.Unlock()
	if len(dropped) > 0 && q.o.OnSuperseded != nil {
		q.o.OnSuperseded(dropped)
	}
	select {
	case q.wake <- struct{}{}:
	default:
	}
}

// Active reports whether anything is queued or playing — the half-duplex
// gate's pause signal.
func (q *Queue) Active() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.playing || len(q.pending) > 0
}

// Stop cancels the in-flight Play, drops queued items (reported via
// OnSuperseded), and joins the worker, returning ctx.Err() if the worker
// outlives the context. Idempotent.
func (q *Queue) Stop(ctx context.Context) error {
	q.cancel()
	q.mu.Lock()
	dropped := make([]string, 0, len(q.pending))
	for _, p := range q.pending {
		dropped = append(dropped, p.ID)
	}
	q.pending = nil
	q.mu.Unlock()
	if len(dropped) > 0 && q.o.OnSuperseded != nil {
		q.o.OnSuperseded(dropped)
	}
	select {
	case <-q.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (q *Queue) run() {
	defer close(q.done)
	for {
		q.mu.Lock()
		if len(q.pending) == 0 {
			q.mu.Unlock()
			select {
			case <-q.wake:
				continue
			case <-q.ctx.Done():
				return
			}
		}
		item := q.pending[0]
		q.pending[0] = Item{}
		q.pending = q.pending[1:]
		q.playing = true
		q.mu.Unlock()

		// Device handoff begins HERE: Play pushes the samples to the
		// device and blocks until consumed, so this callback is within
		// milliseconds of the first sample on the wire.
		if q.o.OnStarted != nil {
			q.o.OnStarted(item.ID)
		}
		err := q.sp.Play(q.ctx, item.PCM, item.Rate)

		q.mu.Lock()
		q.playing = false
		q.mu.Unlock()
		if err != nil {
			// Stop's cancellation is a clean drop, not a failure.
			if !errors.Is(err, context.Canceled) && q.o.OnFailed != nil {
				q.o.OnFailed(item.ID, err)
			}
			continue
		}
		if q.o.OnPlayed != nil {
			q.o.OnPlayed(item.ID)
		}
	}
}

// SpeakerRate is the rate the production LocalSpeaker plays at: 44.1 kHz,
// Supertonic 3's NATIVE WAV rate, so the enqueue resample (and Play's
// safety net) are IDENTITY on the primary path. The old 24 kHz target
// decimated 44.1 kHz audio with plain linear interpolation — no
// anti-alias filter — aliasing everything above 12 kHz into the audible
// band (metallic speech); 44100 removes that step entirely. Items
// synthesized at another rate (the raw-PCM fallback's 24 kHz body) are
// still resampled — upsampling, where linear interpolation is
// artifact-tolerant (imaging, not aliasing).
const SpeakerRate = 44100

// ResamplePCM16 linearly resamples little-endian PCM16 mono audio between
// rates. Identical rates return the input unchanged.
func ResamplePCM16(pcm []byte, fromRate, toRate int) []byte {
	if fromRate == toRate || fromRate <= 0 || toRate <= 0 || len(pcm) < 2 {
		return pcm
	}
	n := len(pcm) / 2
	if n == 0 {
		return pcm
	}
	outLen := (n * toRate) / fromRate
	out := make([]byte, outLen*2)
	for i := 0; i < outLen; i++ {
		// Source position in fixed-point-ish float space.
		pos := float64(i) * float64(fromRate) / float64(toRate)
		idx := int(pos)
		frac := float32(pos - float64(idx))
		a := int16(binary.LittleEndian.Uint16(pcm[idx*2:]))
		b := int16(a)
		if idx+1 < n {
			b = int16(binary.LittleEndian.Uint16(pcm[(idx+1)*2:]))
		}
		v := float32(a) + frac*(float32(b)-float32(a))
		binary.LittleEndian.PutUint16(out[i*2:], uint16(int16(v)))
	}
	return out
}
