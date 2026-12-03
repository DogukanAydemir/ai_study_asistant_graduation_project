"""Academic evaluation and thesis benchmarking suite for lecture summarization."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Sequence

from pydantic import BaseModel, Field
from rouge_score import rouge_scorer

from core.chunker import TextChunker
from core.llm.gemini_provider import GeminiProvider
from core.metrics import PDFIndexPipeline
from core.pdf_processor import PDFProcessor
from core.question_answering import RAGQuestionAnswerer
from core.quiz_generator import QuizGenerator
from core.summarizer import LectureSummarizer, SummaryResult
from utils.exceptions import LectureSummarizerError


class JudgeScores(BaseModel):
    """Structured LLM-as-a-Judge evaluation rubric on a 1-5 integer scale."""

    faithfulness_score: int = Field(ge=1, le=5)
    coverage_score: int = Field(ge=1, le=5)
    clarity_score: int = Field(ge=1, le=5)
    rationale: str = Field(default="")


@dataclass(frozen=True)
class BenchmarkRecord:
    """Single-document evaluation record capturing quality and efficiency metrics."""

    document_name: str
    page_count: int
    word_count: int
    chunk_count: int
    extraction_time_s: float
    summarization_latency_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    rouge_1: float | None
    rouge_2: float | None
    rouge_l: float | None
    faithfulness_score: int | None
    coverage_score: int | None
    clarity_score: int | None


class SummaryEvaluator:
    """Benchmarks generated lecture summaries using ROUGE, LLM-as-a-Judge, and latency/cost tracking."""

    DEFAULT_INPUT_COST_PER_1M: float = 0.30
    DEFAULT_OUTPUT_COST_PER_1M: float = 2.50
    DEFAULT_MAX_JUDGE_CHARS: int = 24000

    _JUDGE_SYSTEM_PROMPT: str = (
        "You are an objective academic evaluator grading an AI-generated study summary "
        "against the original university lecture text.\n"
        "Score strictly on a 1 to 5 integer scale:\n"
        "- faithfulness_score (1-5): 5 means every statement is directly grounded in the lecture "
        "with zero hallucinations; 1 means severe fabrication.\n"
        "- coverage_score (1-5): 5 means all core theorems, definitions, and concepts are covered.\n"
        "- clarity_score (1-5): 5 means clear, cohesive, student-friendly academic structure."
    )

    def __init__(
        self,
        processor: PDFProcessor | None = None,
        chunker: TextChunker | None = None,
        summarizer: LectureSummarizer | None = None,
        judge_client: Any | None = None,
        judge_model: str | None = None,
        input_cost_per_1m: float = DEFAULT_INPUT_COST_PER_1M,
        output_cost_per_1m: float = DEFAULT_OUTPUT_COST_PER_1M,
        judge_provider: Any | None = None,
    ) -> None:
        """Initialize the SummaryEvaluator with pipeline components and pricing rates."""
        self._processor = processor or PDFProcessor()
        self._chunker = chunker or TextChunker()
        self._summarizer = summarizer or LectureSummarizer()
        self._rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True,
        )
        self._input_cost_per_1m = input_cost_per_1m
        self._output_cost_per_1m = output_cost_per_1m

        if judge_provider is not None:
            self._judge_provider: Any = judge_provider
        else:
            self._judge_provider = GeminiProvider(
                model=judge_model,
                client=judge_client,
            )

        self.judge_model: str = self._judge_provider.model_info().model_name

    def compute_rouge(
        self,
        generated_summary: str,
        reference_summary: str,
    ) -> dict[str, float]:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores against a reference summary."""
        scores = self._rouge.score(reference_summary, generated_summary)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rouge2": round(scores["rouge2"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4),
        }

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate API inference cost in USD from prompt and completion token counts."""
        input_cost = (prompt_tokens / 1_000_000.0) * self._input_cost_per_1m
        output_cost = (completion_tokens / 1_000_000.0) * self._output_cost_per_1m
        return round(input_cost + output_cost, 6)

    def score_with_llm_judge(
        self,
        source_text: str,
        summary: SummaryResult,
    ) -> JudgeScores:
        """Score summary faithfulness, coverage, and clarity using LLM-as-a-Judge."""
        truncated_source = source_text[: self.DEFAULT_MAX_JUDGE_CHARS]
        rendered_summary = (
            f"SHORT SUMMARY:\n{summary.short_summary}\n\n"
            f"DETAILED SUMMARY:\n{summary.detailed_summary}\n\n"
            f"KEY POINTS:\n" + "\n".join(f"- {p}" for p in summary.key_points)
        )
        user_prompt = (
            f"SOURCE LECTURE TEXT (excerpt):\n{truncated_source}\n\n"
            f"GENERATED SUMMARY:\n{rendered_summary}"
        )

        response = self._judge_provider.generate_structured(
            system_prompt=self._JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=JudgeScores,
            temperature=0.0,
        )
        return response.parsed

    def evaluate_document(
        self,
        pdf_path: Path,
        reference_summary: str | None = None,
        run_judge: bool = True,
    ) -> BenchmarkRecord:
        """Run end-to-end extraction, summarization, and evaluation on one PDF."""
        file_bytes = pdf_path.read_bytes()

        extract_start = time.perf_counter()
        pdf_data = self._processor.extract(file_bytes)
        extraction_time_s = round(time.perf_counter() - extract_start, 4)

        chunks = self._chunker.split_text(pdf_data.cleaned_text)

        sum_start = time.perf_counter()
        summary = self._summarizer.summarize(chunks)
        summarization_latency_s = round(time.perf_counter() - sum_start, 4)

        usage = self._summarizer.last_usage
        estimated_cost = self.estimate_cost_usd(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

        rouge_scores: dict[str, float | None] = {
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
        }
        if reference_summary and reference_summary.strip():
            computed = self.compute_rouge(
                generated_summary=summary.detailed_summary,
                reference_summary=reference_summary.strip(),
            )
            rouge_scores.update(computed)

        faithfulness: int | None = None
        coverage: int | None = None
        clarity: int | None = None
        if run_judge:
            judge = self.score_with_llm_judge(
                source_text=pdf_data.cleaned_text,
                summary=summary,
            )
            faithfulness = judge.faithfulness_score
            coverage = judge.coverage_score
            clarity = judge.clarity_score

        return BenchmarkRecord(
            document_name=pdf_path.name,
            page_count=pdf_data.page_count,
            word_count=pdf_data.word_count,
            chunk_count=len(chunks),
            extraction_time_s=extraction_time_s,
            summarization_latency_s=summarization_latency_s,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_usd=estimated_cost,
            rouge_1=rouge_scores["rouge1"],
            rouge_2=rouge_scores["rouge2"],
            rouge_l=rouge_scores["rougeL"],
            faithfulness_score=faithfulness,
            coverage_score=coverage,
            clarity_score=clarity,
        )

    @staticmethod
    def export_csv(records: list[BenchmarkRecord], csv_path: Path) -> Path:
        """Write raw benchmark records to a CSV file."""
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(BenchmarkRecord.__dataclass_fields__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(asdict(record))
        return csv_path

    @staticmethod
    def export_thesis_markdown(records: list[BenchmarkRecord], md_path: Path) -> Path:
        """Generate a thesis-ready Markdown summary table with aggregate averages."""
        md_path.parent.mkdir(parents=True, exist_ok=True)

        headers = (
            "| Document | Pages | Words | Chunks | Extract (s) | Sum Latency (s) | "
            "Tokens | Cost (USD) | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Coverage | Clarity |"
        )
        separator = (
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )

        def _fmt_opt(val: float | int | None, decimals: int = 4) -> str:
            if val is None:
                return "N/A"
            if isinstance(val, int):
                return str(val)
            return f"{val:.{decimals}f}"

        rows: list[str] = [
            "# Thesis Evaluation Benchmark Results",
            "",
            headers,
            separator,
        ]

        for r in records:
            rows.append(
                f"| {r.document_name} | {r.page_count} | {r.word_count:,} | {r.chunk_count} | "
                f"{r.extraction_time_s:.3f} | {r.summarization_latency_s:.3f} | "
                f"{r.total_tokens:,} | ${r.estimated_cost_usd:.5f} | "
                f"{_fmt_opt(r.rouge_1)} | {_fmt_opt(r.rouge_2)} | {_fmt_opt(r.rouge_l)} | "
                f"{_fmt_opt(r.faithfulness_score)} | {_fmt_opt(r.coverage_score)} | {_fmt_opt(r.clarity_score)} |"
            )

        if records:
            count = len(records)
            avg_extract = sum(r.extraction_time_s for r in records) / count
            avg_sum = sum(r.summarization_latency_s for r in records) / count
            avg_tokens = sum(r.total_tokens for r in records) / count
            avg_cost = sum(r.estimated_cost_usd for r in records) / count

            def _mean_optional(values: list[float | int | None]) -> str:
                present = [float(v) for v in values if v is not None]
                return f"{(sum(present) / len(present)):.4f}" if present else "N/A"

            rows.append(
                f"| **Mean (n={count})** | — | — | — | "
                f"**{avg_extract:.3f}** | **{avg_sum:.3f}** | **{avg_tokens:.1f}** | "
                f"**${avg_cost:.5f}** | "
                f"**{_mean_optional([r.rouge_1 for r in records])}** | "
                f"**{_mean_optional([r.rouge_2 for r in records])}** | "
                f"**{_mean_optional([r.rouge_l for r in records])}** | "
                f"**{_mean_optional([r.faithfulness_score for r in records])}** | "
                f"**{_mean_optional([r.coverage_score for r in records])}** | "
                f"**{_mean_optional([r.clarity_score for r in records])}** |"
            )

        md_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return md_path

    def evaluate_dataset(
        self,
        samples: list[tuple[Path, str | None]],
        output_dir: Path = Path("eval/results"),
        run_judge: bool = True,
    ) -> list[BenchmarkRecord]:
        """Evaluate a list of (pdf_path, optional_reference_summary) pairs and export reports."""
        records = [
            self.evaluate_document(
                pdf_path=pdf_path,
                reference_summary=ref_summary,
                run_judge=run_judge,
            )
            for pdf_path, ref_summary in samples
        ]
        self.export_csv(records, output_dir / "benchmark_results.csv")
        self.export_thesis_markdown(records, output_dir / "thesis_table.md")
        return records


def _discover_samples(pdf_dir: Path, ref_dir: Path | None) -> list[tuple[Path, str | None]]:
    """Discover PDF files and matching optional ``.txt``/``.md`` reference summaries."""
    samples: list[tuple[Path, str | None]] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reference_text: str | None = None
        if ref_dir is not None and ref_dir.exists():
            for ext in (".txt", ".md"):
                candidate = ref_dir / f"{pdf_path.stem}{ext}"
                if candidate.exists():
                    reference_text = candidate.read_text(encoding="utf-8")
                    break
        samples.append((pdf_path, reference_text))
    return samples


@dataclass(frozen=True)
class EvaluationQuestion:
    """Ground-truth QA evaluation item with expected source page."""

    question: str
    expected_page: int
    expected_keyword: str = ""


@dataclass(frozen=True)
class ProviderBenchmarkRecord:
    """Per-document, per-provider benchmark record across all pipeline stages."""

    provider_name: str
    model_name: str
    document_name: str
    page_count: int
    chunk_count: int
    pdf_processing_s: float
    short_summary_s: float
    detailed_summary_s: float
    qa_retrieval_s: float
    qa_answer_s: float
    qa_retrieval_hit_rate: float
    qa_grounded_rate: float
    quiz_generation_s: float
    quiz_valid: bool
    total_tokens: int


class PipelineEvaluator:
    """Benchmarks PDF BM25 indexing, Short/Detailed Summary, BM25 QA, and Quiz with Gemini."""

    def __init__(self) -> None:
        """Initialize the evaluator with the BM25 indexing pipeline."""
        self._index_pipeline = PDFIndexPipeline()

    def evaluate_document_pipeline(
        self,
        provider: Any,
        pdf_path: Path,
        qa_questions: Sequence[EvaluationQuestion] = (),
        run_quiz: bool = True,
    ) -> ProviderBenchmarkRecord:
        """Run PDF BM25 indexing, Short/Detailed Summary, BM25 QA, and Quiz for Gemini."""
        file_bytes = pdf_path.read_bytes()
        doc_hash = f"eval-{pdf_path.stem}"
        pipeline = PDFIndexPipeline()
        bundle = pipeline.process_and_index(file_bytes=file_bytes, file_hash=doc_hash)

        summarizer = LectureSummarizer(provider=provider)
        short_res = summarizer.generate_short_summary(bundle.chunks)
        detailed_res = summarizer.generate_detailed_summary(bundle.chunks)

        total_tokens = short_res.usage.total_tokens + detailed_res.usage.total_tokens

        qa_retrieval_times: list[float] = []
        qa_answer_times: list[float] = []
        retrieval_hits = 0
        grounded_answers = 0

        if qa_questions:
            qa_engine = RAGQuestionAnswerer(
                search_index=bundle.search_index,
                provider=provider,
            )
            for item in qa_questions:
                ans = qa_engine.answer_question(
                    question=item.question,
                    document_hash=doc_hash,
                )
                qa_retrieval_times.append(ans.retrieval_time_s)
                qa_answer_times.append(ans.generation_time_s)
                total_tokens += ans.usage.total_tokens

                if item.expected_page in ans.page_numbers:
                    retrieval_hits += 1
                if ans.has_sufficient_context and (
                    not item.expected_keyword
                    or item.expected_keyword.lower() in ans.answer.lower()
                ):
                    grounded_answers += 1

        avg_retrieval_s = (
            round(sum(qa_retrieval_times) / len(qa_retrieval_times), 4)
            if qa_retrieval_times
            else 0.0
        )
        avg_answer_s = (
            round(sum(qa_answer_times) / len(qa_answer_times), 4)
            if qa_answer_times
            else 0.0
        )
        hit_rate = (
            round(retrieval_hits / len(qa_questions), 4) if qa_questions else 0.0
        )
        grounded_rate = (
            round(grounded_answers / len(qa_questions), 4) if qa_questions else 0.0
        )

        quiz_s = 0.0
        quiz_valid = False
        if run_quiz:
            quiz_start = time.perf_counter()
            try:
                quiz_res = QuizGenerator(provider=provider).generate_quiz(bundle.chunks)
                quiz_s = round(time.perf_counter() - quiz_start, 4)
                quiz_valid = len(quiz_res.questions) == 5
                total_tokens += quiz_res.usage.total_tokens
            except LectureSummarizerError:
                quiz_s = round(time.perf_counter() - quiz_start, 4)
                quiz_valid = False

        info = provider.model_info()
        return ProviderBenchmarkRecord(
            provider_name=info.provider_name,
            model_name=info.model_name,
            document_name=pdf_path.name,
            page_count=bundle.pdf_data.page_count,
            chunk_count=len(bundle.chunks),
            pdf_processing_s=round(bundle.metrics.total_pdf_processing_s, 4),
            short_summary_s=short_res.latency_s,
            detailed_summary_s=detailed_res.latency_s,
            qa_retrieval_s=avg_retrieval_s,
            qa_answer_s=avg_answer_s,
            qa_retrieval_hit_rate=hit_rate,
            qa_grounded_rate=grounded_rate,
            quiz_generation_s=quiz_s,
            quiz_valid=quiz_valid,
            total_tokens=total_tokens,
        )

    def evaluate_documents(
        self,
        provider: Any,
        documents: Sequence[tuple[Path, Sequence[EvaluationQuestion]]],
        output_dir: Path = Path("eval/results"),
    ) -> list[ProviderBenchmarkRecord]:
        """Run the Gemini + BM25 pipeline across test documents and export CSV + Markdown."""
        records: list[ProviderBenchmarkRecord] = [
            self.evaluate_document_pipeline(
                provider=provider,
                pdf_path=pdf_path,
                qa_questions=questions,
            )
            for pdf_path, questions in documents
        ]

        self.export_csv(records, output_dir / "benchmark_pipeline_results.csv")
        self.export_thesis_markdown(records, output_dir / "benchmark_pipeline_thesis_table.md")
        return records

    @staticmethod
    def export_csv(records: Sequence[ProviderBenchmarkRecord], csv_path: Path) -> Path:
        """Write multi-provider benchmark records to CSV."""
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(ProviderBenchmarkRecord.__dataclass_fields__.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(asdict(rec))
        return csv_path

    @staticmethod
    def export_thesis_markdown(
        records: Sequence[ProviderBenchmarkRecord],
        md_path: Path,
    ) -> Path:
        """Generate a thesis-ready Markdown comparison table across providers and modules."""
        md_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = [
            "# Multi-Provider Benchmark Comparison",
            "",
            "| Provider | Model | Document | PDF (s) | Short (s) | Detailed (s) | "
            "QA Retr (s) | QA Ans (s) | QA Hit | Quiz (s) | Quiz Valid | Tokens |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
        for r in records:
            lines.append(
                f"| {r.provider_name} | {r.model_name} | {r.document_name} | "
                f"{r.pdf_processing_s:.3f} | {r.short_summary_s:.3f} | {r.detailed_summary_s:.3f} | "
                f"{r.qa_retrieval_s:.3f} | {r.qa_answer_s:.3f} | {r.qa_retrieval_hit_rate:.2f} | "
                f"{r.quiz_generation_s:.3f} | {'Yes' if r.quiz_valid else 'No'} | {r.total_tokens:,} |"
            )

        if records:
            providers_seen = sorted({r.provider_name for r in records})
            lines.extend(["", "## Provider Averages", ""])
            lines.append(
                "| Provider | Docs | Avg Short (s) | Avg Detailed (s) | "
                "Avg QA Retr (s) | Avg QA Ans (s) | Avg QA Hit | Avg Quiz (s) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for pname in providers_seen:
                subset = [r for r in records if r.provider_name == pname]
                n = len(subset)
                lines.append(
                    f"| **{pname}** | {n} | "
                    f"{sum(r.short_summary_s for r in subset) / n:.3f} | "
                    f"{sum(r.detailed_summary_s for r in subset) / n:.3f} | "
                    f"{sum(r.qa_retrieval_s for r in subset) / n:.3f} | "
                    f"{sum(r.qa_answer_s for r in subset) / n:.3f} | "
                    f"{sum(r.qa_retrieval_hit_rate for r in subset) / n:.2f} | "
                    f"{sum(r.quiz_generation_s for r in subset) / n:.3f} |"
                )

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return md_path


def main() -> None:
    """CLI entrypoint for running thesis benchmark evaluations."""
    parser = argparse.ArgumentParser(
        description="Run ROUGE and LLM-as-a-Judge evaluation on sample lecture PDFs."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("eval/samples"),
        help="Directory containing sample lecture PDFs.",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("eval/references"),
        help="Optional directory containing matching reference summaries (.txt or .md).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/results"),
        help="Directory where benchmark_results.csv and thesis_table.md are written.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM-as-a-Judge scoring and compute efficiency/ROUGE metrics only.",
    )
    args = parser.parse_args()

    if not args.pdf_dir.exists():
        raise SystemExit(f"Sample PDF directory does not exist: {args.pdf_dir}")

    samples = _discover_samples(args.pdf_dir, args.ref_dir)
    if not samples:
        raise SystemExit(f"No PDF files found in: {args.pdf_dir}")

    evaluator = SummaryEvaluator()
    records = evaluator.evaluate_dataset(
        samples=samples,
        output_dir=args.output_dir,
        run_judge=not args.skip_judge,
    )
    print(f"Evaluated {len(records)} document(s). Reports saved to {args.output_dir}.")


if __name__ == "__main__":
    main()
