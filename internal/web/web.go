// Package web embeds the browser app served by `meshmog up`.
package web

import (
	"embed"
	"io/fs"
)

//go:embed static
var files embed.FS

// Static is the app's file tree (index.html at the root).
func Static() fs.FS {
	sub, err := fs.Sub(files, "static")
	if err != nil {
		panic(err)
	}
	return sub
}
