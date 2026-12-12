package cache

import (
	"context"
	"fmt"
	"time"

	"golang.org/x/sync/singleflight"

	"github.com/jcpsimmons/meshmog/internal/engine"
	"github.com/jcpsimmons/meshmog/internal/model"
)

// Group deduplicates concurrent loads of the same expert so that many tokens
// or layers missing on one expert open a single fetch stream.
//
// The load runs detached from any one caller's context so that a caller
// giving up (hedge loser, cancelled request) does not fail the others that
// joined the same flight; each caller still returns early on its own ctx.
type Group struct{ g singleflight.Group }

func (g *Group) Do(ctx context.Context, k model.Key, fn func(context.Context) (*engine.ExpertWeights, error)) (*engine.ExpertWeights, error, bool) {
	ch := g.g.DoChan(fmt.Sprintf("%d/%d", k.Layer, k.Expert), func() (any, error) {
		fctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 60*time.Second)
		defer cancel()
		return fn(fctx)
	})
	select {
	case r := <-ch:
		if r.Err != nil {
			return nil, r.Err, r.Shared
		}
		return r.Val.(*engine.ExpertWeights), nil, r.Shared
	case <-ctx.Done():
		return nil, ctx.Err(), false
	}
}
