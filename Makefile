
run:
	@uv run python3 src

clean:
	rm -rf src/__pycache__

search:
	uv run src search_dataset --dataset_path datasets_public/public/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results/UnansweredQuestions --k 10

mou:
	uv run ./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json datasets_public/public/AnsweredQuestions/dataset_docs_public.json --k 10 --max_context_length 2000