"""Description of a pipeline: components, arrows, branches, and their checks.

Nothing here runs anything: ``Graph`` is what an executor gets, such as the
one in ``_pipeline_run``. The module imports only the standard library.
"""

import inspect
import itertools
import types
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAliasType,
    TypeVar,
    Union,
    cast,
    dataclass_transform,
    get_args,
    get_origin,
    get_type_hints,
    override,
)

if TYPE_CHECKING:  # The executor imports this module.
    from anybatch_client._pipeline_run import Callback

type Linkable = "Component | Branch | Chain | Sequence[Linkable]"
"""What an arrow can connect; a list stands for parts that run side by side."""


class PipelineError(ValueError):
    """The pipeline is put together wrongly; raised before anything runs."""


@dataclass(frozen=True, slots=True)
class Signature:
    """What a function takes from the data and gives back.

    Attributes
    ----------
    params : dict[str, object]
        Type of each parameter, ``object`` if it is not annotated.
    optional : frozenset[str]
        Parameters with a default.
    returns : object
        Type of the result.
    """

    params: dict[str, object]
    optional: frozenset[str]
    returns: object


class _Linked(ABC):
    """Something arrows can be drawn from and to."""

    @abstractmethod
    def as_chain(self) -> "Chain":
        """See the part as a chain.

        Returns
        -------
        Chain
            A chain of one for a component.
        """

    def __rshift__(self, after: Linkable) -> "Chain":
        """Put something after this part; neither of the two changes.

        Parameters
        ----------
        after : Linkable
            What runs next.

        Returns
        -------
        Chain
            Both together.
        """
        return _link(self.as_chain(), as_chain(after))

    def __rrshift__(self, before: Sequence[Linkable]) -> "Chain":
        """Put this part after a list, which has no arrows of its own.

        Parameters
        ----------
        before : Sequence[Linkable]
            Parts that run side by side.

        Returns
        -------
        Chain
            All of them together.
        """
        return _link(as_chain(before), self.as_chain())


@dataclass_transform(eq_default=False)
class _Declared(_Linked):
    """Makes a dataclass of each subclass, so that none needs ``__init__``.

    A class of its own because type checkers leave out the fields of the very
    class that has ``dataclass_transform``.
    """

    def __init_subclass__(cls, kw_only: bool = False) -> None:
        """Turn the subclass into a dataclass.

        Parameters
        ----------
        kw_only : bool
            Whether its fields can be passed only by name.
        """
        super().__init_subclass__()
        # Compared by identity: two equal components are still two steps.
        _ = dataclass(eq=False, repr=False, kw_only=kw_only)(cls)  # Changes the class itself.


class Component(_Declared, kw_only=True):
    """One unit of work; subclass it, list what it needs, and write ``run``.

    The fields of a subclass become parameters of its constructor, before the
    settings below. ``run`` may be ``async``, for calls of a model, or a plain
    method, for work on the CPU, which then runs in a thread. Its parameters
    are names from the data of the pipeline; one with a default may be missing
    there. One component serves many inputs at once, so ``run`` must not keep
    state in ``self``.

    Attributes
    ----------
    out : str | None
        Name for the result in the data. Without it only ``outcome`` has the
        result.
    inputs : Mapping[str, str] | None
        Names in the data for parameters of ``run`` that are called
        differently, such as ``{"image": "photo"}``.
    each : str | None
        Name of a list in the data. ``run`` is called for all its elements at
        the same time, gets each one as its first parameter, and the result is
        the list of results.
    retries : int | None
        How often to repeat after a passing error, such as no connection, a
        full queue, or `timeout`. The clients inside then do not repeat
        requests themselves, so 3 means at most 4 requests. ``None`` leaves
        retries to the clients.
    retry_on : tuple[type[Exception], ...]
        Other errors worth a repeat, for code of your own.
    timeout : float | None
        Seconds for each attempt. A plain ``run`` cannot be interrupted: the
        pipeline moves on, but its thread works to the end.
    concurrency : int | None
        Calls at a time, over all inputs. Useful with `each`, when 32 photos
        turn into hundreds of crops.
    callbacks : Sequence[Callback]
        Told about this component only, after those of the pipeline.
    name : str | None
        Name in messages and in the diagram; by default that of the class.

    Examples
    --------
    ::

        class Detect(Component):
            client: AsyncClient

            async def run(self, photo: Path) -> list[Detection]:
                return (await self.client.detect(photo)).detections


        find = Detect(yolo, out="boxes", retries=3)
    """

    out: str | None = None
    inputs: Mapping[str, str] | None = None
    each: str | None = None
    retries: int | None = None
    retry_on: tuple[type[Exception], ...] = ()
    timeout: float | None = None
    concurrency: int | None = None
    callbacks: "Sequence[Callback]" = ()
    name: str | None = None

    def __init_subclass__(cls, kw_only: bool = False) -> None:
        """Refuse a field or a method with the name of a setting.

        The constructor would set the attribute anyway, so ``retries = 3`` in
        a class would do nothing.

        Parameters
        ----------
        kw_only : bool
            Whether the fields of the subclass can be passed only by name.

        Raises
        ------
        TypeError
            If there is one.
        """
        clash = Component.__annotations__.keys() & (cls.__dict__.keys() | inspect.get_annotations(cls).keys())
        if clash:
            raise TypeError(f"{cls.__name__} cannot redefine the settings of a component: {', '.join(sorted(clash))}.")
        super().__init_subclass__(kw_only)

    @override
    def as_chain(self) -> "Chain":
        """See the component as a chain.

        Returns
        -------
        Chain
            Only this component.
        """
        return Chain((self,), (), (self,), ((self, None),))

    @override
    def __repr__(self) -> str:
        """Show the name; the fields may hold keys or data.

        Returns
        -------
        str
            Such as ``<Detect>``.
        """
        return f"<{self.name or type(self).__name__}>"


class Branch(_Linked):
    """A choice of what runs next.

    What follows the branch runs after whichever way was chosen.

    Parameters
    ----------
    choose : Callable[..., bool | str]
        Takes values from the data by name, like a component, and returns the
        name of a way; ``True`` and ``False`` stand for ``yes`` and ``no``. It
        runs in the event loop, so it must be quick.
    **ways : Linkable | None
        What runs on each way, or ``None`` for nothing. All of them are known
        in advance, so they are checked and drawn.

    Raises
    ------
    PipelineError
        If the annotated result of `choose` does not fit the ways.

    Examples
    --------
    ::

        find >> Branch(has_boxes, yes=crop >> read, no=whole) >> report
        Branch(kind_of, receipt=read_receipt, passport=read_passport, other=None)
    """

    def __init__(self, choose: Callable[..., bool | str], **ways: Linkable | None) -> None:
        self.choose: Callable[..., bool | str] = choose
        self.ways: dict[str, Chain | None] = {
            label: None if way is None else as_chain(way) for label, way in ways.items()
        }
        self.name: str = getattr(choose, "__name__", type(choose).__name__)
        self.signature: Signature = _read_signature(choose)
        returns = _plain_type(self.signature.returns)
        possible: set[object] | None = None
        if returns is bool:
            possible = {"yes", "no"}
        elif get_origin(returns) is Literal:
            possible = set(get_args(returns))
        if possible is not None and possible != set(ways):
            raise PipelineError(
                f"{self.name} chooses between {sorted(map(str, possible))}, but the branch has {sorted(ways)}."
            )

    @override
    def as_chain(self) -> "Chain":
        """See the branch with all its ways as a chain.

        Returns
        -------
        Chain
            It begins with the choice and ends where any way ends.
        """
        nodes: list[Part] = [self]
        arrows: list[Arrow] = []
        tails: list[tuple[Part, str | None]] = []
        for label, way in self.ways.items():
            if way is None:
                tails.append((self, label))
                continue
            nodes += way.nodes
            arrows += [*(Arrow(self, first, label) for first in way.heads), *way.arrows]
            tails += way.tails
        return Chain(_unique(nodes), _unique(arrows), (self,), _unique(tails))

    def pick(self, arguments: Mapping[str, object]) -> str:
        """Choose a way.

        Parameters
        ----------
        arguments : Mapping[str, object]
            Arguments of ``choose``.

        Returns
        -------
        str
            Name of the way.

        Raises
        ------
        LookupError
            If there is no such way.
        """
        label = self.choose(**arguments)
        if isinstance(label, bool):
            label = "yes" if label else "no"
        if label not in self.ways:
            raise LookupError(f"There is no way {label!r}, only {sorted(self.ways)}.")
        return label


type Part = Component | Branch
"""What arrows really connect, once chains are taken apart."""


@dataclass(frozen=True, slots=True)
class Arrow:
    """One part runs after another.

    Attributes
    ----------
    source : Part
        Where the arrow starts.
    target : Part
        Where it leads.
    label : str | None
        Way of the branch it starts from; ``None`` for a component.
    """

    source: Part
    target: Part
    label: str | None


@dataclass(frozen=True, slots=True, eq=False)
class Chain(_Linked):
    """Components joined by arrows, made by ``>>``.

    It can stand wherever a component can: in a longer chain, in a branch, or
    in several pipelines. The same component met twice is one step, to which
    several arrows lead.

    Attributes
    ----------
    nodes : tuple[Part, ...]
        Components and branches.
    arrows : tuple[Arrow, ...]
        Arrows between them.
    heads : tuple[Part, ...]
        What runs first.
    tails : tuple[tuple[Part, str | None], ...]
        What runs last, with the way for a branch that ends there.
    """

    nodes: tuple[Part, ...]
    arrows: tuple[Arrow, ...]
    heads: tuple[Part, ...]
    tails: tuple[tuple[Part, str | None], ...]

    @override
    def as_chain(self) -> "Chain":
        """Return the chain itself.

        Returns
        -------
        Chain
            This object.
        """
        return self


@dataclass(frozen=True, slots=True)
class Step:
    """A component in its place in a pipeline.

    Attributes
    ----------
    component : Component
        The component with its settings.
    name : str
        Name that is unique in the pipeline.
    run : Callable[..., object]
        Its work.
    signature : Signature
        Parameters and result of `run`.
    names : dict[str, str]
        Name in the data for each parameter.
    each : str | None
        Parameter that gets one element at a time.
    """

    component: Component
    name: str
    run: Callable[..., object]
    signature: Signature
    names: dict[str, str]
    each: str | None


class Graph:
    """A chain that was checked and is ready to run; it does not run itself.

    Whatever runs it needs only this: the parts in `before`, their arguments
    from `needs`, and `is_reached` to follow the arrows.

    Parameters
    ----------
    chain : Linkable
        Components joined by arrows.

    Attributes
    ----------
    chain : Chain
        The same chain.
    steps : dict[Component, Step]
        Components in their places.
    before : dict[Part, set[Part]]
        All parts that are finished before each one, in an order in which
        they can run.
    input_name : str
        Name of the input in the data: the one that no component gives.

    Raises
    ------
    PipelineError
        If the chain cannot work: arrows form a circle, a component needs a
        name that is not there on some way to it, types do not fit, or it is
        not clear which name is the input.
    """

    def __init__(self, chain: Linkable) -> None:
        self.chain: Chain = as_chain(chain)
        self.steps: dict[Component, Step] = {}
        for node in self.chain.nodes:
            if isinstance(node, Component):
                self.steps[node] = self._place(node)
        self.before: dict[Part, set[Part]] = self._order()
        self.input_name: str = self._find_input()
        self._check()

    def draw(self) -> str:
        """Describe the pipeline as a Mermaid flowchart.

        GitHub and many editors show it as a picture in a ``mermaid`` block.

        Returns
        -------
        str
            Text of the flowchart.
        """
        ids = {node: f"n{number}" for number, node in enumerate(self.chain.nodes, 1)}
        lines = ["flowchart TD", f'    start(["{self.input_name}"])']
        for node, key in ids.items():
            if isinstance(node, Branch):
                lines.append(f'    {key}{{"{node.name}?"}}')
                continue
            label = f"<b>{self.steps[node].name}</b>"
            if node.each:
                label += f"<br/>for each of {node.each}"
            if node.out:
                label += f"<br/>gives {node.out}"
            if node.retries:
                label += f"<br/>retries: {node.retries}"
            lines.append(f'    {key}[["{label}"]]' if node.each else f'    {key}["{label}"]')
        lines += [f"    start --> {ids[head]}" for head in self.chain.heads]
        for arrow in self.chain.arrows:
            label = f' -- "{arrow.label}"' if arrow.label else ""
            lines.append(f"    {ids[arrow.source]}{label} --> {ids[arrow.target]}")
        for node, label in self.chain.tails:
            if label:
                lines.append(f'    {ids[node]} -- "{label}" --> {ids[node]}_{label}(["end"])')
        return "\n".join(lines)

    def needs(self, node: Part) -> tuple[Signature, Mapping[str, str], str | None]:
        """Tell what a part takes from the data.

        Parameters
        ----------
        node : Part
            A component or a branch.

        Returns
        -------
        tuple[Signature, Mapping[str, str], str | None]
            Its parameters, their names in the data, and the one that gets an
            element of a list.
        """
        if isinstance(node, Branch):
            return node.signature, {}, None
        step = self.steps[node]
        return step.signature, step.names, step.each

    def is_reached(self, node: Part, results: Mapping[object, object]) -> bool:
        """Tell whether a part has to run.

        Parameters
        ----------
        node : Part
            The part; those before it are finished.
        results : Mapping[object, object]
            Parts that ran; for a branch, the way it chose.

        Returns
        -------
        bool
            False if it has to be passed by.
        """
        return node in self.chain.heads or any(
            arrow.source in results and (arrow.label is None or results[arrow.source] == arrow.label)
            for arrow in self.chain.arrows
            if arrow.target is node
        )

    def _place(self, component: Component) -> Step:
        """Read a component and check its settings.

        Parameters
        ----------
        component : Component
            The component.

        Returns
        -------
        Step
            What the pipeline needs to run it.

        Raises
        ------
        PipelineError
            If a setting does not fit the component.
        """
        base = component.name or type(component).__name__
        taken = {step.name for step in self.steps.values()}
        if component.name in taken:
            raise PipelineError(f"Two components have the name {component.name!r}.")
        name = next(found for n in itertools.count(1) if (found := base if n == 1 else f"{base} {n}") not in taken)
        run = getattr(component, "run", None)
        if not callable(run):
            raise PipelineError(f"{name} has no method run.")
        signature = _read_signature(run)
        names = {param: param for param in signature.params}
        unknown = (component.inputs or {}).keys() - names.keys()
        if unknown:
            raise PipelineError(f"{name}.run has no parameter {', '.join(sorted(unknown))}.")
        names.update(component.inputs or {})
        each = None
        if component.each is not None:
            if not names:
                raise PipelineError(f"{name}.run needs a parameter for the elements of {component.each!r}.")
            each = next(iter(names))
            names[each] = component.each
        if (component.retries or 0) < 0 or (component.concurrency is not None and component.concurrency < 1):
            raise PipelineError(f"{name}: retries cannot be negative, and concurrency must be at least 1.")
        return Step(component, name, run, signature, names, each)

    def _order(self) -> dict[Part, set[Part]]:
        """Find what is always finished before each part.

        Returns
        -------
        dict[Part, set[Part]]
            All parts before each one, in an order in which they can run.

        Raises
        ------
        PipelineError
            If arrows form a circle.
        """
        parents: dict[Part, set[Part]] = {node: set() for node in self.chain.nodes}
        for arrow in self.chain.arrows:
            parents[arrow.target].add(arrow.source)
        try:
            order = list(TopologicalSorter(parents).static_order())
        except CycleError as exc:
            circle = cast(Sequence[Part], exc.args[1])
            raise PipelineError(f"The arrows form a circle: {' >> '.join(map(self._name, circle))}.") from exc
        before: dict[Part, set[Part]] = {}
        for node in order:
            before[node] = set[Part]().union(*(before[parent] | {parent} for parent in parents[node]))
        return before

    def _name(self, node: Part) -> str:
        """Name a part in a message.

        Parameters
        ----------
        node : Part
            A component or a branch.

        Returns
        -------
        str
            Its name.
        """
        return node.name if isinstance(node, Branch) else self.steps[node].name

    def _find_input(self) -> str:
        """Find the name that no component gives.

        Returns
        -------
        str
            Name of the input.

        Raises
        ------
        PipelineError
            If there is not exactly one, for example because of a typo.
        """
        given = {component.out for component in self.steps}
        missing: dict[str, str] = {}
        for node in self.before:
            signature, names, each = self.needs(node)
            for param in signature.params:
                name = names.get(param, param)
                if name not in given and (param not in signature.optional or param == each):
                    _ = missing.setdefault(name, self._name(node))  # The first one is enough for the message.
        if len(missing) == 1:
            return next(iter(missing))
        if not missing:
            raise PipelineError("Every name is given by a component, so there is no place for the input.")
        listed = ", ".join(f"{name!r} ({owner})" for name, owner in missing.items())
        raise PipelineError(f"Only the input may be a name that no component gives, but there are several: {listed}.")

    def _check(self) -> None:
        """Find mistakes that would otherwise show up in the middle of a run.

        Every combination of ways is walked through, because a value may be
        there on one way to a component and missing on another. Their number
        doubles with each branch, which is fine for the few a pipeline has.
        """
        branches = [node for node in self.before if isinstance(node, Branch)]
        for labels in itertools.product(*(branch.ways for branch in branches)):
            chosen = dict(zip(branches, labels, strict=True))
            ran: dict[object, object] = {}
            for node in self.before:
                if self.is_reached(node, ran):
                    ran[node] = chosen[node] if isinstance(node, Branch) else None
            self._check_way(ran)

    def _check_way(self, ran: Mapping[object, object]) -> None:
        """Check names and types for one combination of ways.

        Parameters
        ----------
        ran : Mapping[object, object]
            The parts that run.

        Raises
        ------
        PipelineError
            If something is missing, has another type, or is given twice.
        """
        given: dict[str, Step] = {}
        for component, step in self.steps.items():
            if component in ran and (out := component.out):
                if out in given or out == self.input_name:
                    owner = given[out].name if out in given else "the input"
                    raise PipelineError(f"{step.name} and {owner} can both run and both give {out!r}.")
                given[out] = step
        for node in self.before:
            if node not in ran:
                continue
            known: dict[str, object] = {self.input_name: object}
            for name, step in given.items():
                if step.component in self.before[node]:
                    returns = step.signature.returns
                    known[name] = types.GenericAlias(list, (returns,)) if step.each else returns
            _check_arguments(self._name(node), *self.needs(node), known)


def as_chain(part: Linkable) -> Chain:
    """See anything an arrow can connect as a chain.

    Parameters
    ----------
    part : Linkable
        A component, a branch, a chain, or a list of them.

    Returns
    -------
    Chain
        For a list, all of its parts side by side.

    Raises
    ------
    PipelineError
        If it is something else, or an empty list.
    """
    if isinstance(part, _Linked):
        return part.as_chain()
    if not isinstance(part, Sequence) or isinstance(part, str) or not part:
        raise PipelineError(f"An arrow connects components, branches, and lists of them, not {part!r}.")
    chains = [as_chain(one) for one in part]
    return Chain(
        _unique(node for chain in chains for node in chain.nodes),
        _unique(arrow for chain in chains for arrow in chain.arrows),
        _unique(head for chain in chains for head in chain.heads),
        _unique(tail for chain in chains for tail in chain.tails),
    )


def _link(first: Chain, second: Chain) -> Chain:
    """Put one chain after another.

    Parameters
    ----------
    first : Chain
        What runs first.
    second : Chain
        What runs when all ends of `first` are done.

    Returns
    -------
    Chain
        Both together.
    """
    between = [Arrow(tail, head, label) for tail, label in first.tails for head in second.heads]
    return Chain(
        _unique((*first.nodes, *second.nodes)),
        _unique((*first.arrows, *between, *second.arrows)),
        first.heads,
        second.tails,
    )


def _unique[ItemT](items: Iterable[ItemT]) -> tuple[ItemT, ...]:
    """Drop repeated items.

    Parameters
    ----------
    items : Iterable[ItemT]
        Any hashable items.

    Returns
    -------
    tuple[ItemT, ...]
        The first of each, in order.
    """
    return tuple(dict.fromkeys(items))


def _read_signature(function: Callable[..., object]) -> Signature:
    """Read names and types of the parameters of a function.

    Parameters
    ----------
    function : Callable[..., object]
        ``run`` of a component, or a function that chooses a branch.

    Returns
    -------
    Signature
        What it takes and returns.

    Raises
    ------
    PipelineError
        If it takes ``*args`` or ``**kwargs``, which name nothing.
    """
    hints = get_type_hints(function if hasattr(function, "__annotations__") else type(function).__call__)
    params = inspect.signature(function).parameters
    if any(param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) for param in params.values()):
        raise PipelineError(f"{getattr(function, '__qualname__', function)} must name its parameters, without *args.")
    return Signature(
        params={name: hints.get(name, object) for name in params},
        optional=frozenset(name for name, param in params.items() if param.default is not param.empty),
        returns=hints.get("return", object),
    )


def _check_arguments(
    owner: str, signature: Signature, names: Mapping[str, str], each: str | None, known: Mapping[str, object]
) -> None:
    """Check that all parameters get a value of the right type.

    Parameters
    ----------
    owner : str
        Name of the component or the function, for the message.
    signature : Signature
        What it takes.
    names : Mapping[str, str]
        Name in the data for parameters that are called differently.
    each : str | None
        Parameter that gets an element of a list.
    known : Mapping[str, object]
        Type of each value that is there.

    Raises
    ------
    PipelineError
        If a value is missing or has another type.
    """
    for param, wanted in signature.params.items():
        name = names.get(param, param)
        if name not in known:
            if param in signature.optional and param != each:
                continue
            raise PipelineError(f"{owner} needs {name!r}, but before it there are only: {', '.join(sorted(known))}.")
        given = known[name]
        if param == each:
            arguments = get_args(_plain_type(given))
            given = arguments[0] if arguments else object
        if not _fits(given, wanted):
            raise PipelineError(f"{owner} takes {param}: {_type_name(wanted)}, but {name!r} is {_type_name(given)}.")


def _plain_type(kind: object) -> object:
    """Look behind the name of a type alias.

    Parameters
    ----------
    kind : object
        A type.

    Returns
    -------
    object
        What a ``type X = ...`` stands for; other types as they are.
    """
    while isinstance(kind, TypeAliasType):
        kind = kind.__value__
    return kind


def _fits(given: object, wanted: object) -> bool:
    """Compare two types, in favor of the author when in doubt.

    A type checker would be stricter. This one must never refuse a pipeline
    that works, so what it does not understand fits.

    Parameters
    ----------
    given : object
        Type of a value.
    wanted : object
        Type of a parameter.

    Returns
    -------
    bool
        False only if the value certainly has another type.

    Examples
    --------
    >>> _fits(list[int], list[int]), _fits(list[int], list[str]), _fits(bool, int | None)
    (True, False, True)
    """
    given, wanted = _plain_type(given), _plain_type(wanted)
    if given == wanted or given is object or wanted is object:
        return True
    if get_origin(given) in (Union, types.UnionType):
        return all(_fits(option, wanted) for option in get_args(given))
    if get_origin(wanted) in (Union, types.UnionType):
        return any(_fits(given, option) for option in get_args(wanted))
    if isinstance(given, TypeVar) or isinstance(wanted, TypeVar):
        return True
    given_class, wanted_class = get_origin(given) or given, get_origin(wanted) or wanted
    if given is None or wanted is None or given is types.NoneType or wanted is types.NoneType:
        return {given, wanted} <= {None, types.NoneType}
    if not isinstance(given_class, type) or not isinstance(wanted_class, type):
        return True
    if given_class is int and wanted_class is float:
        return True
    try:
        if not issubclass(given_class, wanted_class):
            return False
    except TypeError:  # A protocol that cannot be checked at runtime.
        return True
    given_args, wanted_args = get_args(given), get_args(wanted)
    # tuple[int, ...] and tuple[int, int] hold different numbers of types.
    if given_class is tuple or len(given_args) != len(wanted_args):
        return True
    return all(_fits(*pair) for pair in zip(given_args, wanted_args, strict=True))


def _type_name(kind: object) -> str:
    """Write a type the way it looks in code.

    Parameters
    ----------
    kind : object
        A type.

    Returns
    -------
    str
        Without the module for a plain class.
    """
    return kind.__name__ if isinstance(kind, type) and not get_args(kind) else str(kind)
