//go:build windows

package main

import (
	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/winui"
)

func runDefault(cfg config.Config, dec *decoder.Decoder, _ int64) error {
	return winui.Run(cfg, dec)
}
