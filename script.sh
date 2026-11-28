# usage: ./script.sh <post-name> "<meta description>"
# e.g.   ./script.sh ai-learns-cetris "Training a reinforcement learning agent to play cetris, by Cedric Sillaber."
POST="${1:?usage: ./script.sh <post-name> \"<description>\"}"
DESCRIPTION="${2:-}"

pandoc "posts/$POST.md" \
  --from markdown+raw_html+tex_math_dollars+tex_math_single_backslash-yaml_metadata_block \
  --template=template.html \
  --standalone \
  --metadata-file=/dev/null \
  --mathjax \
  -V canonical="https://cesipy.github.io/posts/$POST.html" \
  -V description="$DESCRIPTION" \
  -o "posts/$POST.html"
