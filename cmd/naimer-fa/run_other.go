//go:build !windows

package main

import (
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
)

func runDefault(_ config.Config, dec *decoder.Decoder, loadMs int64) error {
	runCLI(dec, loadMs)
	return nil
}
