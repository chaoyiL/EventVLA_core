#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Upload a local dataset directory to a Hugging Face dataset repository.

Usage:
  upload_dataset.sh LOCAL_DATASET REPO_ID [options]

Arguments:
  LOCAL_DATASET            Local dataset directory to upload
  REPO_ID                  Hugging Face repo ID, e.g. username/dataset_name

Options:
  --private                Create a private repo when it does not exist
  --revision REVISION      Target branch/revision (default: main)
  --path-in-repo PATH      Destination inside the repo (default: repo root)
  --include GLOB           Include glob; may be specified multiple times
  --exclude GLOB           Additional exclude glob; may be specified multiple times
  --commit-message TEXT    Commit message
  --create-pr              Upload as a pull request
  --dry-run                Print the resolved command without uploading
  -h, --help               Show this help

Authentication:
  Run `hf auth login` first, or export HF_TOKEN in the environment.

Examples:
  upload_dataset.sh /data/green_clean_05 chaoyi/green_clean_05_eventvla

  upload_dataset.sh /data/green_clean_05 org/green_clean_05_eventvla \
    --private --revision main
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

resolve_hf_cli() {
  if [[ -n "${HF_CLI:-}" ]]; then
    [[ -x "$HF_CLI" ]] || die "HF_CLI is not executable: $HF_CLI"
    printf '%s\n' "$HF_CLI"
    return
  fi

  local candidate
  for candidate in \
    "$(command -v hf 2>/dev/null || true)" \
    "${CONDA_PREFIX:-}/bin/hf" \
    "${HOME}/miniconda3/bin/hf" \
    "${HOME}/anaconda3/bin/hf"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  die "Hugging Face CLI not found. Install it with: pip install -U huggingface_hub"
}

[[ $# -gt 0 ]] || {
  usage
  exit 2
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac

[[ $# -ge 2 ]] || die "LOCAL_DATASET and REPO_ID are required; use --help for usage"

dataset_path=$1
repo_id=$2
shift 2

private=false
revision=""
path_in_repo="."
commit_message=""
create_pr=false
dry_run=false
includes=()
excludes=(
  "**/.cache/**"
  "**/__pycache__/**"
  "**/*.tmp"
  "**/*.part"
  "**/.DS_Store"
)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --private)
      private=true
      shift
      ;;
    --revision)
      [[ $# -ge 2 ]] || die "--revision requires a value"
      revision=$2
      shift 2
      ;;
    --path-in-repo)
      [[ $# -ge 2 ]] || die "--path-in-repo requires a value"
      path_in_repo=$2
      shift 2
      ;;
    --include)
      [[ $# -ge 2 ]] || die "--include requires a glob"
      includes+=("$2")
      shift 2
      ;;
    --exclude)
      [[ $# -ge 2 ]] || die "--exclude requires a glob"
      excludes+=("$2")
      shift 2
      ;;
    --commit-message)
      [[ $# -ge 2 ]] || die "--commit-message requires a value"
      commit_message=$2
      shift 2
      ;;
    --create-pr)
      create_pr=true
      shift
      ;;
    --dry-run)
      dry_run=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

[[ -d "$dataset_path" ]] || die "dataset directory does not exist: $dataset_path"
[[ "$repo_id" == */* ]] || die "REPO_ID must look like username/dataset_name: $repo_id"

dataset_name=$(basename "${dataset_path%/}")
dataset_path=$(realpath "$dataset_path")
if [[ -z "$commit_message" ]]; then
  commit_message="Upload dataset ${dataset_name}"
fi

hf_cli=$(resolve_hf_cli)
command_args=(
  "$hf_cli" upload
  "$repo_id"
  "$dataset_path"
  "$path_in_repo"
  --repo-type dataset
  --commit-message "$commit_message"
)

if [[ "$private" == true ]]; then
  command_args+=(--private)
fi
if [[ -n "$revision" ]]; then
  command_args+=(--revision "$revision")
fi
if [[ "$create_pr" == true ]]; then
  command_args+=(--create-pr)
fi
for pattern in "${includes[@]}"; do
  command_args+=(--include "$pattern")
done
for pattern in "${excludes[@]}"; do
  command_args+=(--exclude "$pattern")
done

echo "Dataset:    $dataset_path"
echo "Size:       $(du -shL "$dataset_path" | cut -f1)"
echo "Files:      $(find -L "$dataset_path" -type f | wc -l)"
echo "Repository: https://huggingface.co/datasets/$repo_id"
echo "Revision:   ${revision:-main}"
echo "Repo path:  $path_in_repo"

printf 'Command:    '
printf '%q ' "${command_args[@]}"
printf '\n'

if [[ "$dry_run" == true ]]; then
  echo "Dry run: no files were uploaded."
  exit 0
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  "$hf_cli" auth whoami >/dev/null 2>&1 || die "not authenticated; run 'hf auth login' or export HF_TOKEN"
fi

# Current Hugging Face uploads use Xet; this enables its high-throughput mode.
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

"${command_args[@]}"
echo "Upload complete: https://huggingface.co/datasets/$repo_id"
