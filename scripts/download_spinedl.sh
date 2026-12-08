#!/usr/bin/env bash
# SpineDL 官方数据集下载脚本（Zenodo record 19371462）
# 用法：bash scripts/download_spinedl.sh [目标目录]
set -euo pipefail
DEST="${1:-./datasets/spinedl}"
mkdir -p "$DEST"
cd "$DEST"
RECORD_URL="https://zenodo.org/api/records/19371462/files"

declare -A FILES=(
  ["Neuron_identification.zip"]="98d2dcf3b7f0ecacf3a5ee5909676bd3"
  ["Structure_identification.zip"]="5e3c634db1145adc136adc1d7c1427ac"
  ["Image Information.xlsx"]="01732860ec8cccfdbb1e4646a4bd6821"
  ["SpineDL overview.png"]="5948887cc39c4281eaa5ff6f2a3beea1"
)

echo "目标目录: $(pwd)"
echo "来源: https://zenodo.org/records/19371462"
for name in "${!FILES[@]}"; do
  expected="${FILES[$name]}"
  enc=$(python3 -c "import urllib.parse; print(urllib.parse.quote('''$name'''))")
  url="${RECORD_URL}/${enc}/content"
  echo "==> 下载: $name"
  echo "    URL: $url"
  curl -L --fail --retry 4 --retry-delay 8 -o "$name" "$url"
  echo "${expected}  ${name}" | md5sum -c -
done

cat > CHECKSUMS.md5 <<'EOF'
98d2dcf3b7f0ecacf3a5ee5909676bd3  Neuron_identification.zip
5e3c634db1145adc136adc1d7c1427ac  Structure_identification.zip
01732860ec8cccfdbb1e4646a4bd6821  Image Information.xlsx
5948887cc39c4281eaa5ff6f2a3beea1  SpineDL overview.png
EOF

echo "全部校验通过。解压："
echo "  unzip Neuron_identification.zip"
echo "  unzip Structure_identification.zip"
echo ""
echo "精确下载 URL："
echo "  https://zenodo.org/api/records/19371462/files/Neuron_identification.zip/content"
echo "  https://zenodo.org/api/records/19371462/files/Structure_identification.zip/content"
echo "  https://zenodo.org/api/records/19371462/files/Image%20Information.xlsx/content"
echo "  https://zenodo.org/api/records/19371462/files/SpineDL%20overview.png/content"
