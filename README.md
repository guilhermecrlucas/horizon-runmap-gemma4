# Horizon Gemma 4 · prévia técnica

Inferência local de texto com Gemma 4 26B A4B IT em UD-Q4_K_M. O usuário baixa o [GGUF do Hugging Face](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) sob os [termos do Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it). Este repositório não redistribui pesos.

## Instalação

Windows 11 x64, Python 3.13 x64 com o launcher py, Microsoft Visual C++ Redistributable x64, 64 GB de RAM e RTX sm_120 com pelo menos 12 GB e driver compatível com CUDA 12.8. Use uma GPU primária. Feche outros consumidores de VRAM. A RTX 5070 é a placa certificada desta prévia. Outras RTX sm_120 são experimentais. A quantidade de SMs pode afetar a igualdade bit a bit.

Na raiz de um clone limpo, abra o PowerShell. O instalador confere o ZIP e as DLLs e instala wheels com hashes. Não há compilação. A instalação e o modelo requerem vários GB livres além dos 16.947.541.728 bytes do GGUF.

~~~powershell
.\setup.ps1
$python = ".\.venv\Scripts\python.exe"
& $python -m horizon_gemma4 fetch
& $python -m horizon_gemma4 chat "Como funciona uma biblioteca de sementes?" --max-tokens 128
& $python -m horizon_gemma4 selftest --quick
& $python -m horizon_gemma4 selftest --full
~~~

Use `fetch --gguf "pasta\modelo.gguf"` para registrar um arquivo existente. O tamanho e o SHA-256 são conferidos antes do uso. HORIZON_GGUF, HORIZON_BIN e HORIZON_CACHE permitem escolher arquivo, pasta de DLLs e pasta de cache. Por padrão o download fica em .cache. A execução dispensa Git. A identidade é o commit registrado pelo setup e o manifesto qualificado pelo selftest. Em uma cópia sem Git, informe o commit ao setup com -Commit ou a identidade ficará UNKNOWN. Execute novamente o setup depois de mudar de commit.

## Uso e limites

O chat aceita um texto ou stdin. Usa o template do GGUF sem raciocínio explícito, greedy desde o primeiro token e parada em EOG. O prefill nativo fixa argmax no primeiro token. Não há controles de amostragem. A saída começa com o primeiro token e segue em blocos de até oito. O TTFT começa no prefill do pedido, após carga e aquecimento. A taxa de decode exclui o primeiro token e inclui a entrega dos blocos seguintes.

O contexto padrão é 32768. Também há --context 8192 e 16384. Entrada formatada mais saída solicitada deve caber no contexto. A sessão escolhe automaticamente de 17 a 63 slots por camada. Até 256 tokens usa short-shared e acima disso usa native. Não há caminho alternativo abaixo de 17 slots. A RAM de processo pode ultrapassar 41 GiB.

O teste rápido verifica os 22 exemplos de tokenização, dez sondas curtas, uma de 8k e o controle público de 4096 tokens (primeiro ID 1558). O completo verifica em C=32768 os seis valores positivos da matriz, 17, 40, 50, 56, 62 e 63, e os extremos nos dois contextos menores. O controle S=0 é uma referência externa congelada para todas as sondas curtas. Esta distribuição nunca executa S=0. A matriz fixa verifica numérica e pode consumir mais VRAM que o modo automático. A mensagem de igualdade se refere aos logits e IDs. Use --log arquivo.jsonl para registrar também a memória, inclusive a indicação within_budget por pedido. [Origem das entradas](horizon_gemma4/data/ORIGINS.md).

## Bench

Baixe da [release b13077](https://github.com/ggml-org/llama.cpp/releases/tag/b13077) os arquivos llama-b13077-bin-win-cuda-13.5-x64.zip e cudart-llama-bin-win-cuda-13.5-x64.zip para a mesma pasta. O comparador requer driver compatível com CUDA 13.5. O kit confere ambos os hashes e usa o servidor oficial em loopback.

~~~powershell
& $python -m horizon_gemma4 bench --llama-zip ".\llama-b13077-bin-win-cuda-13.5-x64.zip" --output outputs\ensaio.jsonl --threads-prefill 20 --threads-decode 28 --warmups 1 --repeats 2
~~~

Cada célula combina domínio, comprimento e motor. O kit alterna blocos de dois domínios em ordem inversa na segunda metade. Um motor por vez, 128 tokens greedy com EOG suprimido, C=32768. O número ideal de threads depende da CPU. Ambos os perfis usam FA, 99 camadas na GPU solicitadas e --load-mode none (mmap desligado nesta versão). O perfil de prefill usa batch e microbatch 2048 e 20 camadas MoE na CPU. O de decode usa 512 e 16. A tabela agrega médias dos pedidos medidos do JSONL. Os tempos do comparador vêm do servidor e excluem HTTP. Os tempos do Horizon são locais, com sincronização no primeiro e último token. O kit é para validação, sem conclusão comparativa.

## Recompilação opcional

Em um prompt x64 do Visual Studio 2022 com CUDA Toolkit 12.8, Ninja e CMake, defina TORCH para a pasta torch do ambiente e GGML_SRC e PACKING_SRC para os dois checkouts indicados em [avisos](THIRD_PARTY_NOTICES.md), respectivamente b13077 e d812350. Execute native\build.cmd e aponte HORIZON_BIN para a pasta native. Qualifique o novo manifesto com selftest --full. O build local usa nomes de símbolos legíveis. O manifesto distribuído mapeia os nomes originais das DLLs de referência.
