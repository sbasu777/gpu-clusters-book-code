#!/usr/bin/env bash
# Chapter 2, section 2.6: dcgmi for the counters you trend and alert on.
#
# Field IDs (see `dcgmi dmon -l`):
#   150  GPU temperature (C)
#   155  power usage (W)
#   100  SM clock (MHz)            -- drops under the throttle point in Figure 2.4
#   112  clock throttle reasons    -- nonzero bitmask means the card is slowing itself
#   310  ECC single-bit volatile   -- correctable; a rising rate is the early warning
#   311  ECC double-bit volatile   -- uncorrectable; nonzero is a problem now
#
# Requires nv-hostengine running (`sudo nv-hostengine` or the dcgm systemd unit).
set -euo pipefail

INTERVAL_MS="${INTERVAL_MS:-1000}"
dcgmi dmon -e 150,155,100,112,310,311 -d "$INTERVAL_MS"
