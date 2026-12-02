"""Keep renamed functions and arguments working while callers migrate.

Both helpers warn with ``FutureWarning`` rather than ``DeprecationWarning``:
Python hides the latter by default unless it comes from ``__main__``, and
these warnings are meant to reach notebook users.
"""

import functools
import warnings


def renamed_arguments(**old_to_new):
    """Accept the old keyword name of each renamed argument, with a warning.

    ``@renamed_arguments(strategy_returns="returns")`` lets
    ``f(strategy_returns=x)`` keep working as ``f(returns=x)``. Positional
    calls are unaffected.
    """
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in old_to_new.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(
                            f"{func.__name__}() got both {old!r} and its new name {new!r}.")
                    warnings.warn(
                        f"{func.__name__}(): the {old!r} argument is now called {new!r}. "
                        "The old name will be removed in a future release.",
                        FutureWarning, stacklevel=2,
                    )
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        wrapper.__renamed_arguments__ = dict(old_to_new)
        return wrapper
    return decorate


def deprecated_alias(func, old_name: str, **old_to_new):
    """``func`` under its old name: warns once per call, then calls ``func``.

    Old keyword names are mapped silently -- the call already warned -- using
    ``func``'s own `renamed_arguments` mapping plus any extra ``old_to_new``.
    """
    mapping = {**getattr(func, "__renamed_arguments__", {}), **old_to_new}

    @functools.wraps(func)
    def alias(*args, **kwargs):
        warnings.warn(
            f"{old_name} is deprecated and will be removed in a future release; "
            f"use {func.__name__} instead.",
            FutureWarning, stacklevel=2,
        )
        for old, new in mapping.items():
            if old in kwargs and new not in kwargs:
                kwargs[new] = kwargs.pop(old)
        return func(*args, **kwargs)

    alias.__name__ = alias.__qualname__ = old_name
    alias.__doc__ = f"Deprecated alias of `{func.__name__}`."
    return alias
