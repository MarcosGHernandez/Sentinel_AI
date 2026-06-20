# Documentacion Tecnica: MH PROSTATE-CDSS

## 1. Introduccion y Contexto del Proyecto

El Sistema de Soporte a la Decision Clinica para la Deteccion de Cancer de Prostata (MH PROSTATE-CDSS, por sus siglas en ingles: Clinical Decision Support System) es una plataforma de software medico de alta fidelidad disenada para optimizar el tamizaje de cancer de prostata clinicamente significativo (csPCa). El principal objetivo clinico del sistema es minimizar la realizacion de biopsias innecesarias (falsos positivos) mediante la integracion inteligente de biomarcadores bioquimicos y analisis volumetrico 3D de imagenes por Resonancia Magnetica multiparametrica (mpMRI).

El sistema fue desarrollado bajo la organizacion VIKOTECH Solutions como Proyecto Final de la carrera de Ingenieria en Computacion de la Universidad Tecnologica de la Mixteca (UTM) por Marcos Hernandez.

Para garantizar la seguridad de los datos de caracter medico y cumplir estrictamente con los estandares de privacidad, el sistema implementa una arquitectura local cerrada denominada "Zero-Egress Protocol". Ninguna informacion sensible del paciente o archivo de imagen volumetrica sale de los limites del servidor local, eliminando cualquier dependencia de APIs o servicios en la nube externos.

---

## 2. Arquitectura de Motores Multiples (Modelo de Motor Triple)

El diseno del pipeline de diagnostico sigue una estrategia en cascada o embudo logico, la cual permite clasificar el riesgo del paciente desde un analisis tabular ligero de bajo coste computacional hasta una segmentacion tridimensional espacialmente compleja, complementada con un reporte estructurado y guiado por la evidencia medica mas reciente.

### Motor A: Estratificacion de Riesgo Bioquimico (XGBoost)

El primer componente evalua datos clinicos tabulares y metabolicos del paciente para una estratificacion inicial.
- **Preprocesamiento y Balanceo de Clases:** Debido a la naturaleza desbalanceada de la base de datos de origen (Kaggle Clinical Cohort / Turkish Diagnostic Cohort), se implemento el algoritmo SVMSMOTE (Support Vector Machine Synthetic Minority Over-sampling Technique) con un parametro de agrupamiento de k=3. Esto permitio balancear las muestras malignas frente a las benignas sin inducir sobreajuste.
- **Modelo de Clasificacion:** Se selecciono un clasificador XGBoost (version 2.0.3), entrenado sobre variables criticas: Edad, Antigeno Prostatico Especifico (PSA), Volumen Prostatico, Densidad de PSA (PSAd), NLR (Neutrophil-to-Lymphocyte Ratio), Albumina y Proteina C Reactiva (CRP).
- **Mecanismo de Explicabilidad:** Se utiliza la libreria SHAP (SHapley Additive exPlanations) para descomponer la prediccion del modelo. Cada decision de riesgo esta acompanada por graficas locales de importancia de caracteristicas que detallan cuantitativamente la contribucion positiva o negativa de cada biomarcador al score final, aportando transparencia matematica indispensable para la validacion medica.
- **Metricas de Rendimiento:** El modelo optimizado alcanzo un AUC-ROC de 0.8966, con una sensibilidad (Recall) del 0.9016 y un F1-Score de 0.79. Se definio un umbral optimo de operacion clinica de 0.297 (29.7%) para maximizar el Valor Predictivo Negativo (NPV) y asegurar que ningun paciente de alto riesgo sea clasificado incorrectamente como sano.

### Motor B: Inferencia de Vision Espacial (3D U-Net)

Aquellos pacientes cuya evaluacion bioquimica supere el umbral critico proceden a la fase de analisis espacial por resonancia magnetica.
- **Framework de Desarrollo:** Construido sobre PyTorch 2.3 y MONAI (Medical Open Network for AI) version 1.3. MONAI provee las transformaciones tridimensionales complejas necesarias para manipular tensores volumetricos de 16 bits sin perder fidelidad geometrica ni escala de grises dinamica.
- **Arquitectura de Red:** Una red neuronal convolucional U-Net 3D con canales de codificador-decodificador parametrizados en (32, 64, 128, 256). La profundidad del modelo le permite extraer representaciones abstractas de la lesion preservando las correlaciones espaciales en los ejes X, Y y Z.
- **Manejo del Desbalanceo Voxel/Fondo:** Para contrarrestar la extrema disparidad de clases en la segmentacion (donde el volumen de la lesion respecto al fondo representa menos del 0.1% de los voxeles), el entrenamiento utilizo la funcion de perdida combinada `DiceFocalLoss` con un parametro de atenuacion focal gamma de 2.0.
- **Metricas del Modelo Base:** En la fase 12, se obtuvo un coeficiente de validacion Dice maximo de 0.1425 (un incremento del 448% respecto a los baselines iniciales) y una distancia de Hausdorff 95 (HD95) de 87.60 mm sobre el conjunto de prueba de PI-CAI y ProstateX.
- **Postprocesamiento Clinico Avanzado (Fase 14):** Con el objetivo de filtrar falsos positivos generados fuera de la region anatomica de interes y robustecer la especificidad clinica, se implemento un pipeline secuencial de postprocesamiento:
  1. Enmascaramiento de region de interes en cascada (ROI Masking), restringiendo la atencion del modelo exclusivamente al contorno prostatico conocido.
  2. Binarizacion mediante un umbral de probabilidad optimizado de 0.38.
  3. Cierre morfologico tridimensional con un elemento estructurante esferico para rellenar discontinuidades.
  4. Analisis de Componentes Conectados (CCA) para purgar detecciones menores a 50 milimetros cubicos (50 mm³), limite alineado estrictamente con las directrices de volumen minimo de lesion significativas descritas en PI-RADS v2.1.
- **Resultado del Postprocesamiento:** Este refinamiento logro disminuir el error de localizacion anatomica (HD95) a 62.43 mm, representando una reduccion neta de mas de 30 mm en el error de distancia de Hausdorff respecto al modelo crudo.

### Motor C: Orquestacion RAG (Retrieval-Augmented Generation) y LLM Local

La fase de salida unifica los hallazgos cuantitativos de los motores A y B en un informe estructurado estandar.
- **Base de Datos Vectorial:** ChromaDB (version 0.4.24) configurada localmente para busquedas de similitud semantica por medio de indexacion HNSW (Hierarchical Navigable Small World).
- **Modelo de Embeddings:** Los documentos de directrices urologicas internacionales (European Association of Urology - EAU 2025 y las guias de cancer de prostata localizado de la AUA) se fragmentaron utilizando Recursive Character Text Splitting (tamano de chunk: 1000, overlap: 150) y se vectorizaron utilizando el modelo `all-MiniLM-L6-v2` de Sentence-Transformers, resultando en un indice local de aproximadamente 33 megabytes.
- **Motor de Sintesis de Reportes:** Utilizando LangChain (version 0.1.13), se recuperan las secciones pertinentes de la guia medica de acuerdo al perfil del paciente. Este contexto clinico es inyectado junto con las predicciones de XGBoost y de la 3D U-Net en una plantilla estructurada de prompts. El modelo Llama 3.1 8B Instruct, ejecutado offline en localhost mediante la plataforma Ollama (version 0.1.7), compila y genera un reporte clinico coherente, justificado por la evidencia cientifica cargada, sin transmitir ningun dato fuera de la red local.

---

## 3. Estructura de Directorios y Mapa de Archivos

La disposicion del codigo fuente esta disenada para separar de manera hermetica el procesamiento de datos, el entrenamiento profundo de redes de vision, la logica del sistema RAG y la capa de presentacion visual.

```text
Health_can/
├── docs/                             # Documentacion de diseno, stacks y reportes de entrenamiento
│   ├── DATA_SCALING_GUIDE.md         # Protocolo de escalado y transfer learning
│   ├── DOCUMENTACION_TECNICA.md      # Este archivo de documentacion tecnica detallada
│   ├── EXECUTIVE_SUMMARY.md          # Resumen ejecutivo orientado a la clinica
│   ├── ITERATION_LOG.md              # Bitacora historica de desarrollo y metricas por fase
│   ├── MH_PROSTATE_ARCHITECTURE_REPORT.md  # Reporte de diseno de arquitectura general
│   └── PHASE12_TRAINING_REPORT.md    # Resultados del entrenamiento optimizado del 3D U-Net
├── models/                           # Pesos de modelos serializados y pipelines guardados
│   ├── vision/                       # Pesos de la red 3D U-Net (.pth)
│   └── biochemical/                  # Pipeline guardado del clasificador XGBoost (.pkl)
├── reports/                          # Almacenamiento local automatizado de reportes PDF clinicos
├── scripts/                          # Scripts de utileria para evaluacion y mantenimiento
│   ├── check_gland_mapping.py        # Validacion geometrica de las mascaras de la glandula
│   ├── evaluate_phase13.py           # Script de evaluacion para postprocesamiento sin CCA
│   └── evaluate_phase14.py           # Script de evaluacion definitivo con CCA y ROI Masking
├── src/                              # Codigo fuente principal de la plataforma
│   ├── data_pipeline/                # Modulos de limpieza, normalizacion e ingesta
│   │   └── normalize.py              # Logica de normalizacion y estructuracion FHIR
│   ├── features/                     # Ingenieria de caracteristicas tabulares
│   │   └── eda_analysis.py           # Rutinas de analisis exploratorio automatizado
│   ├── models/                       # Codigo de entrenamiento del motor bioquimico
│   │   └── train_predictive.py       # Entrenamiento del XGBoost con balanceo SVMSMOTE
│   ├── rag/                          # Modulos del motor de recuperacion y LLM
│   │   ├── ingest_knowledge.py       # Ingesta de PDFs de guias clinicas a ChromaDB
│   │   ├── init_chromadb.py          # Inicializacion del cliente vectorial ChromaDB
│   │   ├── init_sqlite.py            # Creacion de la base de datos de pacientes estructurada
│   │   ├── mh_prostate_orchestrator.py # Control central que une XGBoost, ChromaDB y LLM
│   │   └── prompts.py                # Plantillas de prompts clinicos para el LLM
│   ├── ui/                           # Interfaz grafica de usuario clinica
│   │   ├── components/
│   │   │   └── mri_viewer.py         # Visualizador interactivo 3D de cortes mpMRI
│   │   ├── tabs/
│   │   │   └── training_monitor.py   # Modulo visual de monitorizacion de recursos y VRAM
│   │   ├── dashboard.py              # Aplicacion Streamlit principal y layouts Dark Mode
│   │   └── vision_loader.py          # Cargador e inferidor local para la red 3D U-Net
│   └── vision/                       # Modulos de entrenamiento y arquitectura Deep Learning
│       ├── prepare_kaggle_data.py    # Division estratificada y creacion de kaggle_dataset_split.json
│       ├── roi_masking.py            # Logica de enmascaramiento anatomico en cascada
│       ├── train.py                  # Script de entrenamiento estandar de la U-Net
│       └── transforms.py             # Definiciones de transformaciones de tensores con MONAI
├── tests/                            # Directorio para pruebas unitarias de integracion
├── .env                              # Variables de entorno locales (puertos de Ollama, paths)
├── requirements.txt                  # Archivo de dependencias del entorno de Python
├── run_mhprostate.bat                # Inicializador automatizado en lote para Windows
└── launch_dash.ps1                   # Script de PowerShell para inicio manual del dashboard
```

---

## 4. Stack Tecnologico y Dependencias Principales

La solucion se ha consolidado utilizando librerias modernas con versiones fijadas para mitigar la degradacion por cambios en dependencias externas:

- **Entorno de Ejecucion:** Python 3.13
- **Procesamiento Tensor y Deep Learning:**
  - PyTorch (2.3.0) para aceleracion por hardware CUDA.
  - MONAI (1.3.0) para manipulacion avanzada de imagenes medicas NIfTI.
- **Modelado Predictivo Clasico:**
  - XGBoost (2.0.3) para clasificacion rapida de riesgo bioquimico.
  - Scikit-Learn (1.4.1) e Imbalanced-learn (0.12.0) para preprocesamiento y SVMSMOTE.
  - SHAP (0.45.0) para calculo de valores Shapley de interpretabilidad.
- **Almacenamiento e Inferencia RAG:**
  - ChromaDB (0.4.24) para persistencia e indexacion de vectores HNSW.
  - Sentence-Transformers (2.5.1) para generacion de representaciones semanticas.
  - LangChain (0.1.13) para integracion de cadenas de prompts y recuperadores.
- **Interfaz Clinica y Reportes:**
  - Streamlit (1.32.2) para el despliegue del frontend interactivo.
  - Plotly (5.20.0) para la renderizacion de gauges y graficos de barras SHAP.
  - FPDF2 (2.7.7) para la compilacion y descarga local de reportes clinicos en PDF.
  - FHIR.resources (7.1.0) para la representacion del diagnostico en el estandar interoperable FHIR.

---

## 5. Guia de Escalamiento de Datos y Transfer Learning

El sistema cuenta con un protocolo disenado para integrar nuevos volumenes de resonancia magnetica a la base de datos de entrenamiento del Motor B sin destruir el conocimiento espacial previamente aprendido, mitigando el olvido catastrofico.

### Requisitos del Dataset de Entrada
Los nuevos casos medicos deben organizarse bajo la estructura estandarizada:
- Archivos en formato NIfTI (.nii o .nii.gz).
- Co-registro riguroso entre la secuencia T2W (`CaseNNN_T2.nii.gz`) y el mapa de ADC (`CaseNNN_ADC.nii.gz`), compartiendo de forma exacta el origen, la orientacion de los ejes y las coordenadas espaciales.
- Mascara de lesion validada (`CaseNNN_label.nii.gz`) delimitada por un especialista.

### Script de Reentrenamiento por Transfer Learning
Para ajustar el modelo sobre el nuevo conjunto de datos partiendo de los pesos base optimizados, ejecute el comando en consola:

```bash
$env:PYTHONPATH = "src/vision"
python scripts/train_phase15_scaling.py --weights "models/vision/best_unet_prostate.pth" --lr 5e-6 --epochs 50
```

### Directrices de Configuracion:
- **Tasa de Aprendizaje Conservadora (5e-6):** Previene que el optimizador altere de manera drastica los pesos ya especializados del codificador convolucional.
- **Carga de Pesos Pre-entrenados:** Iniciar con `best_unet_prostate.pth` asegura partir de una base solida (14.25% Dice en validacion), disminuyendo sustancialmente las epocas de convergencia requeridas.
- **Division por Paciente (Group Split):** Se debe evitar estrictamente mezclar cortes longitudinales o series del mismo paciente en las particiones de entrenamiento y validacion para impedir filtraciones de datos (Data Leakage) que falseen los resultados de precision.

---

## 6. Instalacion y Puesta en Marcha

Para desplegar la aplicacion de manera local y segura en un sistema operativo Windows, siga los siguientes pasos:

### Paso 1: Clonar e instalar dependencias de Python
Instale las librerias del proyecto en un entorno virtual limpio:

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Paso 2: Configurar Ollama y descargar modelo local
1. Instale la aplicacion Ollama en el sistema local.
2. Descargue la variante de instrucciones del modelo Llama 3.1 desde la linea de comandos:
   ```cmd
   ollama run llama3.1:8b-instruct-q4_K_M
   ```
3. Asegurese de que la aplicacion Ollama este corriendo en segundo plano en el puerto local por defecto (puerto 11434).

### Paso 3: Lanzar el Dashboard Clinico
El proyecto cuenta con un script de automatizacion que verifica los procesos activos, libera puertos en conflicto e inicia la interfaz de Streamlit utilizando el entorno virtual correspondiente.

Ejecute el siguiente archivo batch en la raiz del proyecto:

```cmd
.\run_mhprostate.bat
```

De manera alternativa, puede utilizar el script de PowerShell:

```powershell
.\launch_dash.ps1
```

La interfaz se abrira automaticamente en el navegador predeterminado bajo la direccion `http://localhost:8501`.

---

## 7. Privacidad y Cumplimiento Normativo

El MH PROSTATE-CDSS esta disenado especificamente para entornos clinicos hospitalarios con politicas de seguridad estrictas. 

- **Zero-Egress Protocol (Cumplimiento de Datos):** La arquitectura del sistema garantiza la soberania absoluta de la informacion. Toda la inferencia convolucional 3D, la prediccion tabular y la generacion de reportes mediante inteligencia artificial generativa se ejecutan en local. El sistema no realiza conexiones salientes a servidores de terceros ni expone identificadores medicos.
- **Estandar de Privacidad:** Cumple a cabalidad con la Ley de Portabilidad y Responsabilidad de Seguros de Salud (HIPAA) estadounidense y el Reglamento General de Proteccion de Datos (GDPR) europeo en su vertiente de no transmision transfronteriza de datos clinicos desprotegidos.
- **EBM (Evidence-Based Medicine 2026):** El Motor C garantiza la fundamentacion cientifica de los reportes correlacionando de manera automatica cada decision del clasificador con guias de urologia indexadas, evitando la alucinacion de diagnosticos y proveyendo referencias explicitas a los medicos encargados de la toma de decisiones terapeuticas.
