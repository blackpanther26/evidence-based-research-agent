import json
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from app.schemas import ResearchPlan
from app.model_adapter import StructuredLLM, LLMResponseError
from app.planner import create_plan, SYSTEM_PROMPT

def test_create_plan():

    expected = ResearchPlan(
        subquestions=[
            "SQLite write concurrency",
            "PostgreSQL write concurrency",
        ]
    )

    llm = Mock(spec=StructuredLLM)
    llm.generate.return_value = expected

    question = "Compare database write concurrency"

    result = create_plan(question, llm)

    assert result == expected

    llm.generate.assert_called_once_with(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=json.dumps({
            "question": question,
        }),
        schema=ResearchPlan,
    )

@pytest.mark.parametrize(
    "question",
    ["", "   ", "?!"],
)
def test_create_plan_rejects_invalid_question(question):

    llm = Mock(spec=StructuredLLM)

    with pytest.raises(ValueError):
        create_plan(question, llm)

    llm.generate.assert_not_called()

@pytest.mark.parametrize(
    "queries",
    [
        [],
        ["one", "two", "three", "four"],
        [""],
        ["   "],
        ["?!"],
        ["a" * 251],
        ["SQLite", "sqlite"],
        ["SQLite transactions", "SQLite   transactions"],
        [123],
    ],
)
def test_invalid_research_plan(queries):

    with pytest.raises(ValidationError):
        ResearchPlan(subquestions=queries)


def test_create_plan_propagates_model_failure():

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = LLMResponseError(
        "Invalid model output"
    )

    with pytest.raises(LLMResponseError):
        create_plan(
            "Compare SQLite and PostgreSQL",
            llm,
        )

def test_single_subquestion_is_valid():

    plan = ResearchPlan(
        subquestions=[
            "SQLite transaction support",
        ]
    )

    assert len(plan.subquestions) == 1
