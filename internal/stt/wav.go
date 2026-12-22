package stt

import "encoding/binary"

// PCM16ToWAV wraps raw PCM16LE samples in a canonical 44-byte RIFF/WAVE
// container, byte-for-byte identical to the Python oracle's output
// (src/audio_server/services/whisper_service.py::pcm16_to_wav, which uses the
// stdlib `wave` module). The layout is the fixed 12-byte RIFF header + 24-byte
// fmt chunk + 8-byte data header, then the payload:
//
//	0  "RIFF"
//	4  chunkSize   = 36 + len(pcm)
//	8  "WAVE"
//	12 "fmt "
//	16 subchunk1Size = 16 (PCM)
//	20 audioFormat   = 1 (PCM)
//	22 numChannels
//	24 sampleRate
//	28 byteRate      = sampleRate * channels * 2
//	32 blockAlign    = channels * 2
//	34 bitsPerSample = 16
//	36 "data"
//	40 dataSize      = len(pcm)
//	44 payload
//
// All integers are little-endian, matching the RIFF spec and Python's `wave`.
func PCM16ToWAV(pcm []byte, sampleRate, channels int) []byte {
	const headerLen = 44
	out := make([]byte, headerLen+len(pcm))

	putStr := func(off int, s string) { copy(out[off:off+4], s) }
	putU32 := func(off int, v uint32) { binary.LittleEndian.PutUint32(out[off:off+4], v) }
	putU16 := func(off int, v uint16) { binary.LittleEndian.PutUint16(out[off:off+2], v) }

	dataSize := uint32(len(pcm))
	putStr(0, "RIFF")
	putU32(4, 36+dataSize) // 4 (WAVE) + 8+16 (fmt) + 8+dataSize (data)
	putStr(8, "WAVE")
	putStr(12, "fmt ")
	putU32(16, 16)                            // fmt subchunk size (PCM)
	putU16(20, 1)                             // audioFormat = PCM
	putU16(22, uint16(channels))              // numChannels
	putU32(24, uint32(sampleRate))            // sampleRate
	putU32(28, uint32(sampleRate*channels*2)) // byteRate
	putU16(32, uint16(channels*2))            // blockAlign
	putU16(34, 16)                            // bitsPerSample
	putStr(36, "data")
	putU32(40, dataSize)

	copy(out[headerLen:], pcm)
	return out
}
