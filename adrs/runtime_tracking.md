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

## Options 

### Each relevant device implements its own tracking

This option just takes what is done for Null Qubit and copies it for any device we want to add runtime tracking to.
This option does not need any new infrastructure, since it would just be an option for the device and each device
can make its own decisions. 

This option is abandoned due to the amount of code duplication, and the subsequent diffulty in updating it.

### Use a device decorator

The [decorator design pattern](https://refactoring.guru/design-patterns/decorator) is a way of attach new
behaviours to existing objects. We would write a new wrapper `RecordingQuantumDevice`. For every method
exposed to the runtime device, this recording would perform tracking and then defer to the target device.

This option is chosen so we only need to implement tracking once.

This option cuts down on any code duplication, but we are then left with problem of configuring how this
wrapping occurs.

### Embedding the configuration in MLIR

Embedding the configuration of the tracking in MLIR either on the device kwargs like Null Qubit or on a
new Device op attribute was prototyped. While embedding the tracking in the device kwargs meant we didn't need
to update any MLIR infrastructure, it stored a "core configuration option" in the same place as "instance-specific options"
and required some problematic parsing of these options in the runtime layer. Adding a new attribute
to the Device Op was also prototyped, but it forced a lot of changes to support the new attirbute.

Under either of these options, adding or removing tracking would force recompilation, even though the tracking
file has zero effect on the compiled program. The tracking file only effects runtime behaviour.

But, embedding the configuration in MLIR means it has everything needed to actually perform the execution and no extra
payload is needed to fully execute the program.