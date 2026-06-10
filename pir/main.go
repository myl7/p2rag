package main

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"time"

	pir "github.com/ahenzinger/simplepir/pir"
)

const (
	logq     = uint64(32)
	secParam = uint64(1 << 10)
)

func envUint(key string, def uint64) uint64 {
	if v := os.Getenv(key); v != "" {
		n, err := strconv.ParseUint(v, 10, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "invalid %s: %v\n", key, err)
			os.Exit(1)
		}
		return n
	}
	return def
}

func main() {
	N := envUint("NUM_ITEMS", 1<<20)
	d := envUint("ENTRY_BITS", 8)
	workers := int(envUint("NUM_WORKERS", 1))

	fmt.Printf("SimplePIR bench: N=%d items, d=%d bits/item, workers=%d\n", N, d, workers)

	scheme := pir.SimplePIR{}
	p := scheme.PickParams(N, d, secParam, logq)

	fmt.Println("Building random DB...")
	DB := pir.MakeRandomDB(N, d, &p)
	fmt.Printf("DB ready. Packing=%d, Ne=%d, L=%d, M=%d\n",
		DB.Info.Packing, DB.Info.Ne, p.L, p.M)

	fmt.Println("Initializing shared state...")
	sharedState := scheme.Init(DB.Info, p)

	fmt.Println("Fake setup (amortized offline, not timed)...")
	serverState, _ := scheme.FakeSetup(DB, p)
	// DB is now squished; Answer only reads it, so goroutines share safely.

	fmt.Printf("Launching %d concurrent queries...\n", workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	start := time.Now()
	for i := 0; i < workers; i++ {
		go func() {
			defer wg.Done()
			_, q := scheme.Query(0, sharedState, p, DB.Info)
			var qs pir.MsgSlice
			qs.Data = append(qs.Data, q)
			scheme.Answer(DB, qs, serverState, sharedState, p)
		}()
	}
	wg.Wait()
	elapsed := time.Since(start)

	fmt.Printf("\nTotal wall time for %d queries: %v\n", workers, elapsed)
	fmt.Printf("Amortized time per query:       %v\n", elapsed/time.Duration(workers))
}
