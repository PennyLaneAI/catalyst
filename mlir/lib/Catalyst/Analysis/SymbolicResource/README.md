# SymbolicResource

Internal C++20 library for symbolic resource counts. It ports PennyLane's
`pennylane2/resource/expression.py` (`Expression`) and the arithmetic helpers PennyLane uses to
resolve Catalyst's resource JSON (`parsing.py`, `extension.py`, `resource.py`).

No MLIR/LLVM dependencies, the same layout as `DecompGraphSolver`. **Not yet used by
`ResourceAnalysis`.**

## Files

| File | Python source |
|------|---------------|
| `Expression.hpp/.cpp` | `expression.py`: `Expression`, `_cast_if_constant`, `_term_to_str` |
| `ResourceArithmetic.hpp/.cpp` | `parsing._safe_ceil`, `parsing._update_resource_dict`, `parsing._generate_display_name_for_symbolic_var`, `extension.weighted_sum`, `resource.num_to_letters` |

Tests: `mlir/unittests/SymbolicResource` (Catch2, target `runner_tests_symbolic_resource`).

## Intended use

`ResourceAnalysis` will merge each callee's resources into the caller as call sites are visited,
removing the need for `getFlattenedResource`:

```cpp
using namespace catalyst::symbolic;
DisplayNames names;                                 // one per QNode, like parse_resources_json
Expression count = tripCount ? Expression(*tripCount)
                             : makeSymbolicCallCount(loopHashHex, names);
updateResourceDict(caller.counts, count, callee.counts);
caller.numQubits = caller.numQubits + count * callee.numQubits;
```

## Differences from Python

* Python values are either plain numbers or `Expression` objects. Here both are `Expression`;
  `isNumber()` records which one Python would hold, and the operators dispatch on it like Python's
  `__add__`/`__radd__`/`__mul__`/`__rmul__`. `Expression(3.0)` is the number `3`;
  `Expression::fromConstant(3.0)` is Python's `Expression(3)` object.
* Coefficients are `double`: integers are exact up to 2^53, and `Fraction` is not supported.
* No exceptions. `toInt`/`toFloat` return `std::nullopt` plus a `ConversionError` where Python
  raises. Type errors are not possible in C++.
* `repr()` prints integral coefficients as ints (Python prints `2.0` for a float coefficient).
* `Expression(RawTerms)` treats a key that cancels an earlier, unsorted copy of itself as removed.
  Python's constructor raises `KeyError` on such a plain dict; its `defaultdict` paths (`__mul__`,
  `subs`) give the same result as here.
