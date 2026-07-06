# Guardrails en sistemas GenAI

Los guardrails son controles que se aplican alrededor de un LLM para que su uso
sea seguro y esté dentro de los límites previstos. Se dividen en guardrails de
entrada, que validan lo que envía el usuario, y guardrails de salida, que
validan o transforman lo que produce el modelo.

Entre los guardrails de entrada están la detección de inyección de prompts
(intentos de anular las instrucciones del sistema), la detección de información
personal identificable (PII) y el control de alcance temático. Entre los de
salida están la redacción de PII, el bloqueo de contenido no fundamentado y la
verificación de que la respuesta cita sus fuentes.

Un patrón habitual es rechazar de forma controlada: si la entrada viola una
política, el sistema responde con un mensaje de rechazo en lugar de invocar al
modelo, ahorrando coste y evitando riesgos.
