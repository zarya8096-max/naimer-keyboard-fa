//go:build !windows && !linux

package main

import (
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
)

func runDefault(_ config.Config, dec *decoder.Decoder, loadMs int64) error {
	vN, bN, tN, f4N, bbN, btN, skN := dec.Stats()
	runCLI(dec, loadMs, vN, bN, tN, f4N, bbN, btN, skN)
	return nil
}
