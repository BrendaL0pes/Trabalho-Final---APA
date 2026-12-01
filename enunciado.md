Trabalho Prático: Desafio de Otimização Logística (Order Picking / SBPO)
1. Visão Geral e Contexto

O objetivo deste trabalho é desenvolver e implementar algoritmos para resolver o Problema de Separação de Pedidos por Ondas (Wave Order Picking Problem), baseado no desafio oficial promovido pelo Mercado Livre em parceria com o Simpósio Brasileiro de Pesquisa Operacional (SBPO 2025).

Os grupos deverão modelar e resolver instâncias do problema, buscando maximizar a eficiência operacional respeitando todas as restrições logísticas de separação e capacidade.

    Repositório oficial e documentação técnica: GitHub - mercadolibre/challenge-sbpo-2025
    Descrição detalhada do problema: pt_problem_description.pdf
    Valores de referência das instâncias: final_phase.pdf (e arquivo best_objectives.csv no repositório)

2. O Que Usar (Ferramentas e Regras)

    Linguagens e Solvers: Permitido o uso de qualquer linguagem ou framework de programação (Java, Python, C++, etc.), bem como o uso de solvers de Programação Linear Inteira (ex.: CPLEX, Gurobi, OR-Tools, HiGHS) e/ou meta-heurísticas (ex.: GRASP, Simulated Annealing, Algoritmos Genéticos, Busca Local).
    Validação de Solução: As soluções geradas devem ser válidas e respeitar estritamente o formato de saída do problema. Recomenda-se utilizar o script oficial de validação (checker.py) disponibilizado no repositório para assegurar a factibilidade da solução.
    Uso de IA: O uso de ferramentas de Inteligência Artificial generativa (ChatGPT, Claude, Copilot, etc.) é livre para ideação, modelagem e codificação. Contudo, o grupo deve dominar e ser capaz de justificar os blocos essenciais de código e decisões matemáticas adotadas.

3. Entregáveis e Apresentação

A entrega final consiste no código-fonte, nos arquivos de solução das instâncias e em uma apresentação síncrona de ao menos 10 minutos por grupo, dividida rigidamente no seguinte formato:

    Minutos 0:00 a 5:00 (5 min) — Entendimento do Problema:
        Explicação clara do problema de otimização, função objetivo e principais restrições consideradas. Se possível, utilizando transições e elementos gráficos para facilitar a compreensão.
    Minutos 5:00 a 20:00 (15 min) — Abordagem e Resultados:
        Apresentação da estratégia algorítmica utilizada (modelo exato, heurística, hibridização, etc.).
        Apresentação comparativa dos resultados obtidos frente aos valores ótimos/de referência oficiais do desafio.

4. Critérios de Avaliação e Composição da Nota

A avaliação será composta por duas frentes: qualidade da solução computacional e apresentação.

    Qualidade da Solução (Competitiva):
        O grupo que obtiver o melhor resultado global (maior valor de função objetivo somado/normalizado nas instâncias avaliadas) receberá nota 10 nesta parcela.
        Os demais grupos receberão notas normalizadas proporcionalmente ao desempenho em relação à melhor solução da turma:
        Nota_solução = 10 × (Desempenho da Equipe / Melhor Desempenho da Turma)
        Soluções infactíveis (que violem restrições do checker.py) receberão pontuação zero na respectiva instância.
    Apresentação e Defesa Técnica:
        Domínio conceitual na explicação do problema (5 min).
        Clareza e rigor técnico na exposição da estratégia e discussão crítica dos resultados (5-15 min).
        Capacidade de responder as eventuais perguntas da banca (Prof. Marcelo e Diogo).
