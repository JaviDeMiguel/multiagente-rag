# LangGraph

LangGraph es una librería para construir aplicaciones con LLMs modeladas como
grafos de estado. Cada nodo es una función que recibe un estado compartido y
devuelve una actualización parcial de ese estado. Las aristas condicionales
permiten enrutar el flujo según el contenido del estado, y los ciclos permiten
implementar bucles de razonamiento o de auto-corrección.

A diferencia de una cadena lineal, un grafo puede volver atrás: por ejemplo, un
nodo crítico puede rechazar una respuesta y devolver el control a un nodo de
recuperación para intentarlo de nuevo. Esto habilita patrones agénticos como el
supervisor que coordina a varios agentes especializados.

El estado se define normalmente como un diccionario tipado (TypedDict) con
reductores que indican cómo combinar las actualizaciones de cada nodo. El grafo
se compila una vez y luego se invoca con un estado inicial.
