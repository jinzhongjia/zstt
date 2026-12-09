// zstt C ABI 的 Go (cgo) 消费者示例。
//
// 运行: zig build -Doptimize=ReleaseFast && \
//   CGO_LDFLAGS="-L../../zig-out/lib -lzstt -Wl,-rpath,$PWD/../../zig-out/lib" \
//   CGO_CFLAGS="-I../../include" go run main.go
package main

/*
#cgo CFLAGS: -I../../include
#cgo LDFLAGS: -lzstt
#include "zstt.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

func main() {
	fmt.Println("version:", C.GoString(C.zstt_version()))

	bad := C.CString("/nonexistent/zstt-model")
	defer C.free(unsafe.Pointer(bad))
	var eng *C.zstt_engine
	rc := C.zstt_engine_create(bad, &eng)
	fmt.Println("create(bad path) rc =", rc)
	if rc == C.ZSTT_OK {
		fmt.Fprintln(os.Stderr, "expected error")
		os.Exit(1)
	}
	C.zstt_engine_destroy(nil)
	fmt.Println("go cgo smoke OK")
}
