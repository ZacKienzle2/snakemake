# This test code was written by the `hypothesis.extra.ghostwriter` module
# and is provided under the Creative Commons Zero public domain dedication.

import snakemake.resources
import typing
from hypothesis import given, strategies as st

# Strategies narrowed to resource expressions: arithmetic over the names of a namespace,
# with leading and trailing spaces and tabs, which eval strips from a string.
operand = r"(x|y|0|[1-9][0-9]{0,2}|min\(x, ?y\)|max\(x, ?y\))"


@given(
    globals=st.fixed_dictionaries({"x": st.integers(), "y": st.integers()}),
    locals=st.none(),
    source=st.from_regex(
        rf"[ \t]{{0,2}}{operand}( ?[-+*] ?{operand}){{0,3}}[ \t]{{0,2}}",
        fullmatch=True,
    ),
)
def test_equivalent_eval__eval_expression(
    globals: typing.Dict[str, typing.Any], locals, source: str
) -> None:
    result_eval = eval(source, globals=globals, locals=locals)
    result__eval_expression = snakemake.resources._eval_expression(
        source=source, globals=globals
    )
    assert result_eval == result__eval_expression, (
        result_eval,
        result__eval_expression,
    )

    assert result_eval == result__eval_expression, (
        result_eval,
        result__eval_expression,
    )
