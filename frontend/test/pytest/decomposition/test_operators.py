import pennylane2 as qp

Operator = getattr(qp.core, "Operator2", None) or qp.core.Operator


class WorkWireRoot(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class WorkWireBridge(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class TradeGate(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class WorkWireCycleGate(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class IndirectCycleGate(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class CycleBridge(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class CacheRoot(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class EstimateRoot(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class EstimateMiddle(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class ParameterizedGate(Operator):
    dynamic_argnames = ("theta",)

    def __init__(self, theta, wires):
        super().__init__(theta=theta, wires=wires)


class RootA(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class RootB(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class SharedLeaf(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class TransitionGate(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class CyclicGate(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class SymbolicRoot(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class SymbolicLeaf(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class CacheLeaf(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class ContextRoot(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class ContextLeaf(Operator):
    def __init__(self, wires):
        super().__init__(wires=wires)


class RepeatedGate(Operator):
    """A minimal gate for testing capture-session deduplication."""

    def __init__(self, wires):
        super().__init__(wires=wires)
