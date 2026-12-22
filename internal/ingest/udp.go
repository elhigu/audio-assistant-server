// This file is part of package ingest; see parse.go for the package doc.
package ingest

import (
	"errors"
	"fmt"
	"log/slog"
	"net"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// requestedRCVBUF is the kernel receive buffer size requested for the UDP
// socket, in bytes (Python oracle: _REQUESTED_RCVBUF, 4 MiB). Linux caps
// this at net.core.rmem_max; the setsockopt is best effort — smaller limits
// silently degrade to the default buffer. Benchmark senders push audio
// faster than real time and the first frame blocks on wakeword model load,
// so the default (~212KB) drops datagrams under such bursts.
const requestedRCVBUF = 4 * 1024 * 1024

// recvTimeout is the per-read deadline; a timeout is not an error, the loop
// simply re-checks the stop flag (Python oracle: recv_timeout=0.5,
// socket.timeout → continue).
const recvTimeout = 500 * time.Millisecond

// stopJoinTimeout bounds how long Stop waits for the receiver goroutine to
// exit after closing the socket (Python oracle: thread.join(timeout=2.0)).
const stopJoinTimeout = 2 * time.Second

// UDPServer is a goroutine-backed UDP receiver feeding an ingestion Service,
// mirroring the Python oracle's adapters/udp_input.py::UDPInputAdapter.
// start()/stop() are synchronous while ingestion stays asynchronous to the
// caller.
//
// Device identification: an empty deviceID gives each peer address its own
// device ("udp:<ip>:<port>"), yielding per-device buffering at the service;
// a fixed deviceID collapses all peers into one device.
//
// Frames are delivered with source "udp". The receiver never logs
// ingestion failures itself — ProcessPacket absorbs (and logs) them per
// Task 3's decision; the only receive-loop error log is "udp receive
// failed on port %d".
type UDPServer struct {
	host     string
	port     int
	svc      *Service
	deviceID string // fixed device id; empty → per-peer udp:<ip>:<port>

	mu        sync.Mutex
	conn      *net.UDPConn
	done      chan struct{} // closed when the receiver goroutine exits
	boundPort int
	started   bool

	stopping atomic.Bool
}

// NewUDPServer creates a UDP adapter for host:port feeding svc. An empty
// deviceID assigns each peer its own device ("udp:<ip>:<port>"); a non-empty
// deviceID collapses all peers into that one device. The socket is bound
// lazily by Start (port 0 → ephemeral).
func NewUDPServer(host string, port int, svc *Service, deviceID string) *UDPServer {
	return &UDPServer{
		host:     host,
		port:     port,
		svc:      svc,
		deviceID: deviceID,
	}
}

// Start binds the socket, requests the enlarged SO_RCVBUF, and launches the
// receiver goroutine. Bind failure returns the error (Python: OSError from
// bind propagates after closing the socket). Starting an already-started
// adapter returns the error "adapter already started" (Python:
// RuntimeError).
func (s *UDPServer) Start() error {
	s.mu.Lock()
	if s.started {
		s.mu.Unlock()
		return errors.New("adapter already started")
	}
	// ListenPacket binds (host, port) like the oracle's
	// sock.bind((host, port)) — accepting hostnames and the "0.0.0.0"
	// wildcard. For network "udp" the result is a *net.UDPConn; the cast
	// gives access to SyscallConn (SO_RCVBUF) and ReadFromUDP.
	pconn, err := net.ListenPacket("udp", net.JoinHostPort(s.host, strconv.Itoa(s.port)))
	if err != nil {
		s.mu.Unlock()
		return err
	}
	conn, ok := pconn.(*net.UDPConn)
	if !ok {
		s.mu.Unlock()
		_ = pconn.Close()
		return fmt.Errorf("unexpected packet conn type %T for udp listener", pconn)
	}
	done := make(chan struct{})
	boundPort := conn.LocalAddr().(*net.UDPAddr).Port
	s.conn = conn
	s.boundPort = boundPort
	s.done = done
	s.started = true
	s.stopping.Store(false)
	s.mu.Unlock()

	enlargeReceiveBuffer(conn)

	// conn/done/boundPort are captured locals: Stop may concurrently nil the
	// struct fields, and the loop must close exactly the channel Start made.
	go s.receiveLoop(conn, done, boundPort)

	slog.Info(fmt.Sprintf("udp input listening on %s:%d", s.host, boundPort))
	return nil
}

// enlargeReceiveBuffer requests the 4 MiB kernel receive buffer, best
// effort (Python: sock.setsockopt(SOL_SOCKET, SO_RCVBUF, _REQUESTED_RCVBUF)
// with OSError → debug log). The kernel may cap the request at
// net.core.rmem_max and doubles the value internally.
func enlargeReceiveBuffer(conn *net.UDPConn) {
	sc, err := conn.SyscallConn()
	if err != nil {
		slog.Debug("could not enlarge SO_RCVBUF; using defaults", "error", err)
		return
	}
	var setErr error
	if ctrlErr := sc.Control(func(fd uintptr) {
		setErr = syscall.SetsockoptInt(int(fd), syscall.SOL_SOCKET, syscall.SO_RCVBUF, requestedRCVBUF)
	}); ctrlErr != nil {
		setErr = ctrlErr
	}
	if setErr != nil {
		slog.Debug("could not enlarge SO_RCVBUF; using defaults", "error", setErr)
	}
}

// BoundPort returns the actual bound UDP port (0 when not started). Useful
// with port 0 (Python: bound_port, None when not started).
func (s *UDPServer) BoundPort() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.boundPort
}

// Stop signals the receiver, closes the socket, and waits up to 2s for the
// receiver goroutine to exit. Idempotent; after it returns the adapter may
// be started again (the oracle's stop() resets its thread/socket state the
// same way).
//
// The error return is always nil for oracle parity: Python's stop()
// swallows close OSErrors and ignores a join timeout.
func (s *UDPServer) Stop() error {
	s.mu.Lock()
	conn, done := s.conn, s.done
	s.conn, s.done = nil, nil
	s.boundPort = 0
	s.started = false
	s.mu.Unlock()

	if conn == nil {
		return nil // already stopped: idempotent
	}
	s.stopping.Store(true)
	_ = conn.Close() // oracle: except OSError: pass
	if done != nil {
		select {
		case <-done:
		case <-time.After(stopJoinTimeout):
			// oracle: thread.join(timeout=2.0) does not raise on timeout
		}
	}
	return nil
}

// receiveLoop reads datagrams until the stop flag is set, the socket errors,
// or the socket is closed. A read timeout (0.5s) is not an error — the loop
// re-checks the stop flag. Each datagram is handed to ProcessPacket in its
// OWN freshly allocated slice: the raw-PCM path of ParseAudioPacket aliases
// its input (the oracle's bytes were immutable), and the service retains the
// payload in its per-device buffer, so a shared read buffer would corrupt
// earlier packets and overstate payloads with the 65535-byte tail.
func (s *UDPServer) receiveLoop(conn *net.UDPConn, done chan struct{}, boundPort int) {
	defer close(done)

	buf := make([]byte, 65535) // recvfrom(65535)
	for {
		_ = conn.SetReadDeadline(time.Now().Add(recvTimeout))
		n, addr, err := conn.ReadFromUDP(buf)
		if err != nil {
			var netErr net.Error
			if errors.As(err, &netErr) && netErr.Timeout() {
				continue // Python: socket.timeout → continue
			}
			if s.stopping.Load() {
				break // closed by Stop(): expected, silent
			}
			slog.Error(fmt.Sprintf("udp receive failed on port %d", boundPort), "error", err)
			break
		}

		deviceID := s.deviceID
		if deviceID == "" && addr != nil {
			deviceID = fmt.Sprintf("udp:%s:%d", addr.IP.String(), addr.Port)
		}
		data := make([]byte, n)
		copy(data, buf[:n])
		s.svc.ProcessPacket(data, "udp", deviceID)
	}

	slog.Debug(fmt.Sprintf("udp receiver stopped for port %d", boundPort))
}
