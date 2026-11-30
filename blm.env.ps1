# blm 本地环境变量（PowerShell）
# 用法：cd e:\workspace\llm\blm; . .\blm.env.ps1

$env:BLM_ARTIFACTS = 'e:\workspace\llm\blm\artifacts_bpe'
$env:BLM_MYQA      = 'e:\workspace\llm\blm\data\my.jsonl'

# 本地没有这份语料就保持注释
# $env:BLM_CORPUS  = 'e:\workspace\llm\blm\data\pretrain_t2t_mini.jsonl'
