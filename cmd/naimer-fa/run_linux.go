//go:build linux

package main

import (
	"os"

	"github.com/naimer-fa/naimer-fa/internal/config"
	"github.com/naimer-fa/naimer-fa/internal/decoder"
	"github.com/naimer-fa/naimer-fa/internal/linuxui"
)

func runDefault(cfg config.Config, dec *decoder.Decoder, _ int64) error {
	return linuxui.Run(cfg, dec, linuxui.Options{
		Injector: os.Getenv("NAIMER_FA_INJECTOR"),
		Device:   os.Getenv("NAIMER_FA_DEVICE"),
	})
}
