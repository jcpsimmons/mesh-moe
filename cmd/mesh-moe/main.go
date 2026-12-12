// Command mesh-moe is the CLI and p2p daemon for hybrid MoE inference.
package main

import (
	"os"

	"github.com/jcpsimmons/mesh-moe/internal/cli"
)

func main() {
	if err := cli.NewRoot().Execute(); err != nil {
		os.Exit(1)
	}
}
