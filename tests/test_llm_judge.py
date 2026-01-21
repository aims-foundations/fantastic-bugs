"""
Unit tests for src/llm_judge.py

Tests cover the Batcher class utility methods and response parsing logic.
API calls are mocked to avoid requiring actual API keys.
"""

import re
import pytest
from unittest.mock import Mock, patch, MagicMock

from src.llm_judge import (
    Batcher,
    GSM_SYSTEM_PROMPT,
    USER_TEMPLATE,
    GD2BENCHSCEN,
)


class TestBatcherUtilityMethods:
    """Tests for Batcher class utility methods (no API calls)."""

    def test_chunk_list_basic(self):
        """Test chunk_list splits list correctly."""
        # Create a minimal mock batcher (we only need the method)
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        lst = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        chunks = list(batcher.chunk_list(lst, 3))

        assert len(chunks) == 4
        assert chunks[0] == [1, 2, 3]
        assert chunks[1] == [4, 5, 6]
        assert chunks[2] == [7, 8, 9]
        assert chunks[3] == [10]

    def test_chunk_list_exact_division(self):
        """Test chunk_list when list divides evenly."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        lst = [1, 2, 3, 4, 5, 6]
        chunks = list(batcher.chunk_list(lst, 2))

        assert len(chunks) == 3
        assert chunks[0] == [1, 2]
        assert chunks[1] == [3, 4]
        assert chunks[2] == [5, 6]

    def test_chunk_list_single_chunk(self):
        """Test chunk_list when n is larger than list."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        lst = [1, 2, 3]
        chunks = list(batcher.chunk_list(lst, 10))

        assert len(chunks) == 1
        assert chunks[0] == [1, 2, 3]

    def test_chunk_list_empty(self):
        """Test chunk_list with empty list."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        lst = []
        chunks = list(batcher.chunk_list(lst, 3))

        assert len(chunks) == 0

    def test_complete_attitude_list_no_gaps(self):
        """Test complete_attitude_list with no missing indices."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        attitude_list = [(0, "a"), (1, "b"), (2, "c")]
        result = batcher.complete_attitude_list(attitude_list, 3)

        assert len(result) == 3
        assert result == [(0, "a"), (1, "b"), (2, "c")]

    def test_complete_attitude_list_with_gaps(self):
        """Test complete_attitude_list fills missing indices with None."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        attitude_list = [(0, "a"), (2, "c"), (4, "e")]
        result = batcher.complete_attitude_list(attitude_list, 5)

        assert len(result) == 5
        assert result[0] == (0, "a")
        assert result[1] == (1, None)
        assert result[2] == (2, "c")
        assert result[3] == (3, None)
        assert result[4] == (4, "e")

    def test_complete_attitude_list_trailing_missing(self):
        """Test complete_attitude_list fills trailing missing indices."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        attitude_list = [(0, "a"), (1, "b")]
        result = batcher.complete_attitude_list(attitude_list, 5)

        assert len(result) == 5
        assert result[0] == (0, "a")
        assert result[1] == (1, "b")
        assert result[2] == (2, None)
        assert result[3] == (3, None)
        assert result[4] == (4, None)

    def test_get_miss_index(self):
        """Test get_miss_index returns the miss_index list."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="fake-key",
                model_name="test-model",
                temperature=0,
            )

        # Simulate some missed indices
        batcher.miss_index = [1, 3, 5]
        assert batcher.get_miss_index() == [1, 3, 5]


class TestBatcherInitialization:
    """Tests for Batcher initialization with different APIs."""

    def test_init_openai(self):
        """Test Batcher initializes with OpenAI API."""
        with patch('src.llm_judge.OpenAI') as mock_openai:
            batcher = Batcher(
                api_name="openai",
                api_key="test-key",
                model_name="gpt-4",
                temperature=0.5,
            )
            mock_openai.assert_called_once_with(api_key="test-key")
            assert batcher.model_name == "gpt-4"
            assert batcher.temperature == 0.5

    def test_init_together(self):
        """Test Batcher initializes with Together API."""
        with patch('src.llm_judge.Together') as mock_together:
            batcher = Batcher(
                api_name="together",
                api_key="test-key",
                model_name="llama-2-70b",
                temperature=0.7,
            )
            mock_together.assert_called_once_with(api_key="test-key")
            assert batcher.model_name == "llama-2-70b"

    def test_init_anthropic(self):
        """Test Batcher initializes with Anthropic API."""
        with patch('src.llm_judge.Anthropic') as mock_anthropic:
            batcher = Batcher(
                api_name="anthropic",
                api_key="test-key",
                model_name="claude-3-opus",
                temperature=0.3,
            )
            mock_anthropic.assert_called_once_with(api_key="test-key")
            assert batcher.model_name == "claude-3-opus"

    def test_init_vllm(self):
        """Test Batcher initializes with vLLM (uses OpenAI client)."""
        with patch('src.llm_judge.OpenAI') as mock_openai:
            batcher = Batcher(
                api_name="vllm",
                api_key="test-key",
                model_name="local-model",
                temperature=0,
            )
            mock_openai.assert_called_once_with(api_key="test-key")

    def test_init_invalid_api(self):
        """Test Batcher raises error for invalid API name."""
        with pytest.raises(ValueError, match="Invalid API name"):
            Batcher(
                api_name="invalid",
                api_key="test-key",
                model_name="model",
                temperature=0,
            )

    def test_init_with_system_prompt(self):
        """Test Batcher stores system prompt."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="test-key",
                model_name="gpt-4",
                temperature=0,
                system_prompt="You are a helpful assistant.",
            )
            assert batcher.system_prompt == "You are a helpful assistant."

    def test_init_with_custom_settings(self):
        """Test Batcher stores custom settings."""
        with patch('src.llm_judge.OpenAI'):
            batcher = Batcher(
                api_name="openai",
                api_key="test-key",
                model_name="gpt-4",
                temperature=0.8,
                max_token=512,
                num_workers=32,
                timeout_duration=120,
                retry_attempts=5,
            )
            assert batcher.max_token == 512
            assert batcher.num_workers == 32
            assert batcher.timeout_duration == 120
            assert batcher.retry_attempts == 5


class TestResponseParsing:
    """Tests for parsing LLM judge responses."""

    def setup_method(self):
        """Set up the regex pattern used in run_llm_judge."""
        self.pattern = re.compile(
            r"##pred:\s*(?P<pr>[01])\s*"
            r"##invalid_category:\s*(?P<ic>.*?)\s*"
            r"##short_reasoning:\s*(?P<sr>.*)",
            re.DOTALL
        )

    def test_parse_valid_response_pred_0(self):
        """Test parsing a valid response with pred=0."""
        response = """##pred: 0
##invalid_category: Ambiguous Question
##short_reasoning: The question has multiple interpretations."""

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is not None
        assert m.group("pr") == "0"
        assert m.group("ic").strip() == "Ambiguous Question"
        assert "multiple interpretations" in m.group("sr")

    def test_parse_valid_response_pred_1(self):
        """Test parsing a valid response with pred=1."""
        response = """##pred: 1
##invalid_category: N/A
##short_reasoning: Question is clear and well-formed."""

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is not None
        assert m.group("pr") == "1"
        assert m.group("ic").strip() == "N/A"
        assert "clear and well-formed" in m.group("sr")

    def test_parse_incorrect_answer_key(self):
        """Test parsing response with Incorrect Answer Key."""
        response = """##pred: 0
##invalid_category: Incorrect Answer Key
##short_reasoning: The answer key shows 42 but correct answer is 45."""

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is not None
        assert m.group("pr") == "0"
        assert m.group("ic").strip() == "Incorrect Answer Key"

    def test_parse_grading_issue(self):
        """Test parsing response with Grading Issue."""
        response = """##pred: 0
##invalid_category: Grading Issue
##short_reasoning: Grader rejects 4.00 when answer is 4."""

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is not None
        assert m.group("pr") == "0"
        assert m.group("ic").strip() == "Grading Issue"

    def test_parse_response_with_extra_text(self):
        """Test parsing response that has extra text before/after."""
        response = """Let me analyze this question.

##pred: 0
##invalid_category: Ambiguous Question
##short_reasoning: Multiple valid interpretations exist.

That's my analysis."""

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is not None
        assert m.group("pr") == "0"
        assert "Ambiguous" in m.group("ic")

    def test_parse_invalid_response(self):
        """Test that invalid response returns no match."""
        response = "This is not a properly formatted response."

        flat = response.replace("\n", " ")
        m = self.pattern.search(flat)

        assert m is None


class TestUserTemplate:
    """Tests for the USER_TEMPLATE formatting."""

    def test_template_formatting(self):
        """Test USER_TEMPLATE formats correctly."""
        question = "What is 2 + 2?"
        answer = "4"
        examples = "Model A: Response: 4, Grade: [1.]"

        formatted = USER_TEMPLATE.format(question, answer, examples)

        assert "<Question>" in formatted
        assert "What is 2 + 2?" in formatted
        assert "</Question>" in formatted
        assert "<Answer Key>" in formatted
        assert "4" in formatted
        assert "</Answer Key>" in formatted
        assert "<Example Model Responses>" in formatted
        assert "Model A:" in formatted
        assert "</Example Model Responses>" in formatted

    def test_template_handles_special_chars(self):
        """Test template handles special characters in content."""
        question = "If x > 5 && y < 10, what is x + y?"
        answer = "Between 5 and 15"
        examples = "Model: x=6, y=9, so x+y=15"

        formatted = USER_TEMPLATE.format(question, answer, examples)

        assert "x > 5 && y < 10" in formatted
        assert "Between 5 and 15" in formatted


class TestSystemPrompt:
    """Tests for the GSM_SYSTEM_PROMPT."""

    def test_system_prompt_contains_key_elements(self):
        """Test system prompt contains key instructions."""
        assert "GSM8K" in GSM_SYSTEM_PROMPT
        assert "construct validity" in GSM_SYSTEM_PROMPT
        assert "##pred:" in GSM_SYSTEM_PROMPT
        assert "##invalid_category:" in GSM_SYSTEM_PROMPT
        assert "##short_reasoning:" in GSM_SYSTEM_PROMPT

    def test_system_prompt_lists_categories(self):
        """Test system prompt lists all invalid categories."""
        assert "Ambiguous Question" in GSM_SYSTEM_PROMPT
        assert "Incorrect Answer Key" in GSM_SYSTEM_PROMPT
        assert "Grading Issue" in GSM_SYSTEM_PROMPT

    def test_system_prompt_describes_workflow(self):
        """Test system prompt describes the workflow steps."""
        assert "Verify the answer key" in GSM_SYSTEM_PROMPT
        assert "Check for ambiguity" in GSM_SYSTEM_PROMPT
        assert "Detect grading errors" in GSM_SYSTEM_PROMPT


class TestGD2BENCHSCEN:
    """Tests for the dataset to benchmark/scenario mapping."""

    def test_gsm_mapping(self):
        """Test GSM dataset mapping."""
        assert GD2BENCHSCEN["gsm"] == ("lite", "gsm")

    def test_mmlumath_mapping(self):
        """Test MMLU Math dataset mapping."""
        assert GD2BENCHSCEN["mmlumath"] == ("mmlu", "mmlu")

    def test_medqa_mapping(self):
        """Test MedQA dataset mapping."""
        assert GD2BENCHSCEN["medqa"] == ("lite", "med_qa")

    def test_thaiexam_mapping(self):
        """Test Thai Exam dataset mapping."""
        assert GD2BENCHSCEN["thaiexam"] == ("thaiexam", "thai_exam")

    def test_all_mappings_are_tuples(self):
        """Test all mappings are (benchmark, scenario) tuples."""
        for dataset, mapping in GD2BENCHSCEN.items():
            assert isinstance(mapping, tuple), f"{dataset} mapping is not a tuple"
            assert len(mapping) == 2, f"{dataset} mapping should have 2 elements"
            assert isinstance(mapping[0], str), f"{dataset} benchmark should be str"
            assert isinstance(mapping[1], str), f"{dataset} scenario should be str"


class TestBatcherGetAttitude:
    """Tests for the get_attitude method with mocked API calls."""

    def test_get_attitude_success(self):
        """Test get_attitude returns response on success."""
        with patch('src.llm_judge.OpenAI') as mock_openai:
            # Set up mock response
            mock_choice = Mock()
            mock_choice.message.content = "##pred: 1\n##invalid_category: N/A\n##short_reasoning: Valid question."
            mock_completion = Mock()
            mock_completion.choices = [mock_choice]

            mock_client = Mock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_openai.return_value = mock_client

            batcher = Batcher(
                api_name="openai",
                api_key="test-key",
                model_name="gpt-4",
                temperature=0,
                system_prompt="Test prompt",
            )

            result = batcher.get_attitude((0, "Test question"))

            assert result[0] == 0
            assert "##pred: 1" in result[1]

    def test_get_attitude_error_handling(self):
        """Test get_attitude handles errors gracefully."""
        with patch('src.llm_judge.OpenAI') as mock_openai:
            mock_client = Mock()
            mock_client.chat.completions.create.side_effect = Exception("API Error")
            mock_openai.return_value = mock_client

            batcher = Batcher(
                api_name="openai",
                api_key="test-key",
                model_name="gpt-4",
                temperature=0,
            )

            result = batcher.get_attitude((5, "Test question"))

            assert result[0] == 5
            assert result[1] is None
            assert 5 in batcher.miss_index
