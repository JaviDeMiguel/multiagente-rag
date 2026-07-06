# Retrieval-Augmented Generation (RAG)

RAG combina un modelo de lenguaje con un sistema de recuperación de información.
En lugar de responder solo con el conocimiento paramétrico del modelo, primero
se recuperan fragmentos relevantes de un corpus externo y se le pasan al modelo
como contexto. Así la respuesta se fundamenta en fuentes concretas y se reduce
la alucinación.

El flujo típico tiene tres fases: indexado (dividir los documentos en fragmentos
y calcular sus embeddings), recuperación (embeber la pregunta y buscar los
fragmentos más similares por distancia de coseno) y generación (pedir al modelo
una respuesta usando solo esos fragmentos como contexto).

La calidad de un sistema RAG depende tanto del recuperador como del generador.
Por eso se evalúan por separado: métricas de recuperación como context
precision y context recall, y métricas de generación como faithfulness.
