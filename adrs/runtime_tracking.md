# Configure resource tracking per runtime invocation

Runtime resource tracking solves two major purposes:

1) Providing a more concrete version of resource profiling than `analyze` or `estimate`, supporting the development of quantum resource efficent algorithms
2) Providing inspectability and debugging, like logging

`analyze` performs resource profiling on the MLIR itself. While this allows it to occur at any point, or even multiple points, it
struggles to handle resources that depend on dynamic information, such as mid circuit measurements and dynamic control flow.
That's where `track` and runtime resource tracking will come in. Any 

## Previous implementations

Tape-based PennyLane runtime resource tracking occured via the `qp.Tracker` object placed in the `Device.tracker` property. When tracking was enabled via context manager, the device itself could choose arbitary inforamtion to store for later inspection.
While the information was customizable on a per-device basis, almost all devices just choose to log the exact same things,
leading to a lot of code duplication.

In Catalyst, runtime tracking was implemented strictly for Null Qubit. This follows the same pattern as the tape-based implementation,
where each device needs to rewrite their own runtime tracking. Due to this, it was only ever implemented for Null Qubit. Given Null Qubit doesn't actually perform any real computations, it is also a nerfed version of resource tracking and unable to actually factor in mid circuit measurement results.

## Design considerations

To implement a future-facing version of runtime resource tracking we want:

* To be able to attach runtime tracking to arbitrary devices without the need for bespoke implementations and code duplication
* To modify the minimum amount of catalyst of infrastructure to allow this
* To tie into existing specifications for resource profiling used by analyze and estimate like the JSON file spec and frontend parsing

Out of scope for the moment are:

* Multiple qnode executions
* One qnode containing multiple executions, like those created by split-non-commuting or dynamic-one-shot