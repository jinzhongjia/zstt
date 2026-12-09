# Writing Zig inline assembly

This project pins Zig **0.17.1** (CI installs exactly that version — see
`.github/workflows/ci.yml`). Inline-assembly syntax is version-specific:
constraint letters, clobber lists, and even the names in error messages
change between Zig releases. Everything here was checked against 0.17.1;
when in doubt, the ground truth is the standard library shipped with your
toolchain (`std/lang/assembly.zig`, `std/zig/system/x86.zig`,
`std/os/linux.zig`, `std/os/linux/aarch64.zig`).

The only production inline assembly today is CPU feature detection in
`src/platform/cpu.zig` (CPUID/XGETBV on x86_64). That code has been written
wrong several times — almost always by copying GCC/Clang inline assembly
from C examples. Zig's syntax looks similar but is not the same language.
This document lists the rules that matter, the errors they produce when
violated, and copy-paste starters that are known to compile.

## 1. Anatomy

```zig
asm volatile (TEMPLATE
    : OUTPUTS
    : INPUTS
    : CLOBBERS
);
```

- **TEMPLATE** is a comptime string: one instruction (`"cpuid"`) or several
  lines with `\\` line strings. `%[name]` inside the template is replaced by
  the operand named `name`. The assembler is LLVM's integrated assembler:
  on x86_64 it expects **Intel syntax** by default, so registers in the
  template are written bare (`mov rax, %[p]`), *not* AT&T-style (`%rax`).
- **`volatile`** (before the parenthesis) marks the asm as having side
  effects: the compiler must not delete it, move it across other code, or
  assume it is pure. Use it for anything with side effects or ordering
  requirements (CPUID, syscalls, barriers). All std examples use it.
- **OUTPUTS**: zero or more `[name] "constraint" (variable)` entries. The
  variable must be a mutable lvalue (`var`); the compiler writes the
  register/memory result back into it after the asm runs.
- **INPUTS**: zero or more `[name] "constraint" (expression)` entries. The
  expression is evaluated and placed in the constrained location first.
- **CLOBBERS**: registers / flags / memory your template destroys but that
  are not listed as outputs. Can also be omitted entirely when there are
  none (see std's CPUID below).
- Empty sections may be written as a bare `:` line, or the trailing
  sections may be omitted altogether.

### Return-style asm (single output)

When the asm produces exactly one value, you can skip naming an output
variable and make the whole `asm` an expression:

```zig
return asm volatile ("svc #0"
    : [ret] "={x0}" (-> u64),          // <- u64 is the asm expression's type
    : [number] "{x8}" (number),
    : clobbers);
```

`-> T` is allowed for **one output only**. Two `-> u64` outputs fail with
`inline assembly allows up to one output value` (verified). For zero or
2+ outputs, use named output variables as in sections 4–5.

## 2. Constraints

A constraint string is an LLVM inline-asm constraint (the same alphabet
LLVM accepts from Clang), *not* GCC's. The prefix before the register
class carries the direction:

| Prefix | Meaning |
|---|---|
| `=` | output, write-only |
| `+` | read-write (input also required) |
| `&` (after `=`/`+`) | early-clobber: this output must not share a location with any input, because the asm writes it before reading all inputs |

Outputs **must** start with `=` or `+`. An output written as plain
`"{ecx}"` fails with `invalid constraint: '{ecx}'`. Prefer dedicated
registers in braces when the instruction dictates them, generic classes
when the compiler may choose:

| Constraint | Meaning |
|---|---|
| `={eax}`, `={rax}` | specific x86 register, width follows the braces (`eax`=32-bit, `rax`=64-bit) |
| `={x0}`, `={w0}` | specific AArch64 register (`x`=64-bit, `w`=32-bit) |
| `={x10}` | RISC-V register by number |
| `=r` / `r` | any register of the class (compiler picks; `+r` for read-write) |
| `=&r`, `=&{eax}` | early-clobber output (`&` goes right after `=`/`+`, *inside-the-braces* form `={&eax}` is rejected: `invalid register constraint`) |
| `m` | memory operand: the value is placed in memory and `%[name]` expands to a memory reference |
| `i` | immediate constant (used for fixed syscall numbers, member access, etc.) |
| `X` | "any immediate/constant" — used with `%[name:P]` in naked functions (section 8) |

Rules that bite in practice:

- **Width must match.** The register in braces and the Zig operand type
  should agree (`{eax}` ↔ `u32`, `{rax}` ↔ `u64`, `{x0}` ↔ `u64`,
  `{w0}` ↔ `u32`). Zig/LLVM will happily compile a mismatch and silently
  truncate or zero-extend — verified: a `u64` bound to `={eax}` compiled
  and produced the low 32 bits. You get no error, just wrong values.
- **Implicit registers must be pinned.** If an instruction reads an input
  from a fixed register (CPUID's leaf in `eax`, `xgetbv`'s index in
  `ecx`, syscall number in `x8`), declare that input with the explicit
  brace constraint. A generic `"r"` input may be allocated to any other
  register and the instruction reads garbage. This is the single most
  common semantic (not compile-time) inline-asm bug.
- **GCC single-letter constraints are not Zig syntax.** `"=a"`, `"a"`,
  `"b"`, `"c"`, `"d"` (GCC register classes) are rejected. Write the
  explicit register: `={eax}`, `{eax}`, `={ebx}`, …

## 3. Clobbers are a struct literal, never a string

This is the exact mistake that broke `src/platform/cpu.zig` on
Zig 0.17.1 (see `e8e0fd2`): code copied from C used `: "memory"` and
`"=a"`/`"a"` constraints, producing

```
error: expected type 'lang.assembly.Clobbers__struct_32', found '*const [6:0]u8'
    : "memory"
```

Zig clobbers are a packed-struct literal whose fields are per-architecture
(`std.lang.assembly.Clobbers`; the struct tag number in the error varies by
version/arch — ignore it, read the fields in your toolchain's source):

```zig
asm volatile ("nop"
    :
    :
    : .{ .memory = true });        // x86_64: memory, cc, eax, ecx, edx, ...
```

- `.memory = true` — the template may read/write memory through addresses
  the compiler cannot see (raw pointers, syscall buffers, MMIO). Without
  it the compiler may hoist loads/stores across your asm or keep stale
  values in registers. When in doubt on a syscall or a raw store, set it.
- `.cc = true` / `.eflags = true` (x86), `.nzcv = true` (AArch64) — the
  template destroys condition codes that surrounding code still needs.
  Many comparison instructions (`cmp`, `subs`) set flags implicitly.
- Register fields (`.ecx = true`, `.x1 = true`, `.v0 = true`, …) — for
  registers your template writes but that are not outputs. If the register
  is an output, an input, or a read-write operand, do **not** also list it
  as a clobber.
- The list may be omitted entirely if nothing is clobbered. std's CPUID
  (section 4) omits it: CPUID writes only its four result registers, all
  declared as outputs.

For AArch64 syscalls, std defines a shared clobber set in
`std/os/linux/aarch64.zig` (caller-saved `x1`–`x18`, `z0`–`z31`, …) rather
than repeating it per syscall. Copy that pattern instead of hand-listing
registers per call site.

## 4. x86_64 specifics

- Template registers are bare Intel syntax. A literal `%` in the template
  starts a placeholder, so a register operand someone might write from C
  examples must be escaped: `%%rax` in the template, otherwise
  `invalid operand: '%rax'`.
- Placeholders expand to the register the compiler allocated:
  `"mov %[src], %[dst]"` with `src`/`dst` constraints `r` becomes e.g.
  `mov esi, edi`. With explicit constraints like `{eax}` it expands to
  `eax` itself.
- **Tied operands** (input and output in the same physical register) are
  the standard CPUID idiom. Two equivalent spellings:
  1. separate variables: input `[leaf] "{eax}" (leaf_id)` plus output
     `[eax] "={eax}" (eax)` — LLVM allocates both to `eax`, the input is
     consumed before the output is read back;
  2. read-write: one entry `[v] "+{eax}" (v)` (or `+r` for a free choice).
- Multiple outputs are fine with named variables (never with `->`).

Production example (`src/platform/cpu.zig`, compile-verified on
x86_64-linux-gnu with 0.17.1):

```zig
fn cpuid(leaf: u32, subleaf: u32) CpuidResult {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx)
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf)
        : .{ .memory = true }
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}
```

`xgetbv` needs `ecx = 0` as an *input*. Two correct spellings exist —
declare it as an input (what this project does):

```zig
asm volatile ("xgetbv"
    : [lo] "={eax}" (lo),
      [hi] "={edx}" (hi)
    : [ecx] "{ecx}" (@as(u32, 0))
    : .{ .memory = true }
);
```

or set it inside the template and list it as a clobber (what std does in
`std/zig/system/x86.zig`, using return-style for the single output):

```zig
return asm volatile (
    \\ xor %%ecx, %%ecx
    \\ xgetbv
    : [_] "={eax}" (-> u32),
    :
    : .{ .edx = true, .ecx = true });
```

A two-output starter (RDTSC) — note there is no clobber list because both
destroyed registers are outputs:

```zig
var lo: u32 = undefined;
var hi: u32 = undefined;
asm volatile ("rdtsc"
    : [lo] "={eax}" (lo),
      [hi] "={edx}" (hi));
```

## 5. AArch64 specifics

- Use `{xN}` for 64-bit operands and `{wN}` for 32-bit ones; the width
  rule from section 2 applies with the same silent-truncation hazard.
- Syscall numbers go in `x8`, arguments in `x0`–`x7`, result in `x0`.
  std's Linux syscall wrapper is the reference pattern (return-style,
  one output):

```zig
pub fn syscall1(number: SYS, arg1: syscall_arg_t) u64 {
    return asm volatile ("svc #0"
        : [ret] "={x0}" (-> u64),
        : [number] "{x8}" (@backingInt(number)),
          [arg1] "{x0}" (arg1),
        : clobbers);   // std's shared clobber set, incl. .memory where needed
}
```

- Reading system registers uses `mrs` with a u64 output — verified to
  cross-compile for `aarch64-linux-gnu` (execution is runtime-dependent:
  most OS-level registers fault from EL0, so this is a compile pattern,
  not a suggestion to execute it):

```zig
return asm volatile ("mrs %[ret], cntvct_el0"
    : [ret] "={x0}" (-> u64));
```

## 6. Multi-line templates and labels

```zig
asm volatile (
    \\ // align stack and save func,arg
    \\ and x1,x1,#-16
    \\ stp x0,x3,[x1,#-16]!
    \\
    \\ // syscall
    \\ mov x8,#220
    \\ svc #0
    \\
    \\ cbz x0,1f
    \\ ret
    \\1:
);
```

- `\\` lines concatenate; empty `\\` is a blank line. Comments (`//` on
  AArch64, `#` on x86) inside the template are fine.
- Use **numeric local labels** (`1:`, `1f`, `1b`) for branches inside the
  template. They are scoped to the template instance and cannot collide
  when the same asm is inlined at multiple sites. Named labels in a
  template can collide or leak into the surrounding assembly — avoid them.

## 7. Guarding by architecture (and why "it cross-compiles" proves nothing)

Zig analyzes function bodies lazily: asm inside a comptime-dead branch is
never analyzed, so it is never checked. This is how the old (broken)
`cpuid` survived: on aarch64 the early return in `detectX86` was known at
comptime, `cpuid()` was never analyzed, and the baseline x86_64 cross
build compiled the dispatch call sites out entirely. The bug only showed
up on a native x86_64 build. Two consequences:

1. **Always gate arch-specific asm behind a comptime-known condition**,
   so other-arch builds don't analyze it:

```zig
fn detectX86() Features {
    if (comptime builtin.cpu.arch != .x86_64) return Features{};
    // x86_64 asm below is only analyzed on x86_64 targets
    ...
}
```

   or a `switch (builtin.cpu.arch)` with one arm per architecture.
2. **A passing cross-compile of other targets says nothing about your
   asm.** Verify every architecture you touch (checklist in section 9).

`src/root.zig` has a `test { std.testing.refAllDecls(@This()); }` block,
which forces analysis of all declarations in *test* builds. That helps:
`zig build test -Dtarget=x86_64-linux-gnu` will surface asm errors for a
foreign target at compile time even though running the test binary then
fails (wrong architecture to exec). Compile errors appear first.

## 8. Naked functions (advanced)

A `callconv(.naked)` function's body must be a single `asm volatile`;
there is no prologue, so stack setup/alignment is entirely your problem.
The `%[name:P]` modifier prints the operand as a symbol/reference and
pairs with the `"X"` constraint to materialize a function pointer:

```zig
fn fiberEntry() callconv(.naked) void {
    switch (builtin.cpu.arch) {
        .x86_64 => asm volatile (
            \\ leaq 8(%%rsp), %%rdi
            \\ jmp %[entry:P]
            :
            : [entry] "X" (&entry),
        ),
        .aarch64 => asm volatile (
            \\ mov x0, sp
            \\ b %[entry]
            :
            : [entry] "X" (&entry),
        ),
        else => |arch| @compileError("unimplemented architecture: " ++ @tagName(arch)),
    }
}
```

Only reach for this when you truly need control of the function boundary
(fiber/context switches). Everything else belongs in a normal function —
the compiler's register allocation is the thing inline asm hands control
back to, and fighting it in a naked function is the hardest variant.

## 9. Checklist before submitting asm changes

1. `zig version` is the pinned one (0.17.1). A different toolchain masks
   or invents errors; CI asserts the version for this reason.
2. Native: `zig build test --summary all` — including a test that
   actually *executes* the asm, not only compiles it (see
   `test "cpu detect runs"` in `src/platform/platform.zig`).
3. Per architecture touched: `zig build -Dtarget=<arch>-<os> -Doptimize=ReleaseFast`
   (compile-only is enough to catch constraint/clobber errors), plus the
   repo's cross matrix in CI.
4. Every implicit register operand is pinned with braces; operand widths
   match their registers (`eax`/`u32`, `rax`/`u64`, `w0`/`u32`, `x0`/`u64`).
5. `.memory = true` is set iff the template touches memory the compiler
   cannot model; registers the template writes are outputs, inputs,
   read-write operands, or clobbers — never undeclared.
6. Return-style `-> T` only when there is exactly one output.
7. x86_64 templates: Intel syntax, `%%` for literal registers, numeric
   labels only.

## 10. Error-message cheat sheet (0.17.1, verified)

| Message | Cause | Fix |
|---|---|---|
| `expected type 'lang.assembly.Clobbers__struct_N', found '*const [6:0]u8'` | GCC-style string clobber (`: "memory"`) | `.{ .memory = true }` struct literal |
| `invalid constraint: '{ecx}'` | output without `=`/`+` prefix | `={ecx}`, or `+{ecx}` if read-write |
| `invalid register constraint: '={&eax}'` | `&` inside braces | `=&{eax}` or `=&r` |
| `invalid operand: '%rax'` | unescaped `%` register in x86_64 template | `%%rax` |
| `inline assembly allows up to one output value` | `-> T` used with 2+ outputs | named output variables |
| compiles, silently wrong results | generic `"r"` for a pinned-register input, width mismatch, missing `.memory` | brace-pin the register, match widths, add the clobber |

## 11. Related pitfall: aligning embedded data for casts

Inline asm is not the only place Zig's debug safety catches UB that
ReleaseFast lets slide. `@embedFile` returns `[]const u8` (alignment 1);
casting its pointer to `[*]const u32` with `@ptrCast(@alignCast(...))`
panics with `incorrect alignment` in Debug whenever the embedded blob
lands unaligned. This bit the Vulkan shader loading in
`src/platform/vulkan.zig`. **Fix:** copy the bytes into an aligned buffer
and cast that:

```zig
if (spv.len > 16384) return null;
var spv_buf: [16384]u8 align(4) = undefined;
@memcpy(spv_buf[0..spv.len], spv);
// .p_code = @ptrCast(&spv_buf)
```
