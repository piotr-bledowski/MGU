using System.Linq;
using UnityEngine;
using UnityEngine.UI;
using Unity.Barracuda;

public class ImageNetClassifier : MonoBehaviour
{
    [Header("Model")]
    public NNModel modelAsset;
    [Tooltip("Used when modelAsset is null; path under Resources/ without extension")]
    [SerializeField] string resourcesModelPath = "NNModels/imagenet_classifier";

    [Header("Scene")]
    public bool autoConfigureScene = true;
    public bool spawnDemoObjects = false;

    [Header("Camera")]
    public Camera sourceCamera;
    public int inputSize = 224;

    [Header("UI")]
    public Text resultText;

    [Header("Settings")]
    public int topK = 5;

    string[] _labels;
    Model _model;
    IWorker _worker;
    RenderTexture _rt;
    Camera _cameraOnThisObject;
    RawImage _cameraFeed;

    void Start()
    {
        if (autoConfigureScene)
            ConfigureScene();

        if (modelAsset == null && !string.IsNullOrEmpty(resourcesModelPath))
            modelAsset = Resources.Load<NNModel>(resourcesModelPath);

        if (sourceCamera == null)
            sourceCamera = GetComponent<Camera>() ?? Camera.main;

        var labelAsset = Resources.Load<TextAsset>("imagenet_classes");
        if (labelAsset != null)
        {
            _labels = labelAsset.text.Split(
                new[] { '\r', '\n' },
                System.StringSplitOptions.RemoveEmptyEntries
            );
        }
        else
        {
            _labels = new string[1000];
            for (int i = 0; i < _labels.Length; i++)
                _labels[i] = $"class_{i}";
        }

        if (modelAsset == null)
        {
            if (resultText != null)
                resultText.text =
                    "No NNModel: assign in Inspector or copy ONNX to Resources/"
                    + resourcesModelPath
                    + ".onnx";
            return;
        }

        if (sourceCamera == null)
        {
            Debug.LogError("ImageNetClassifier: no Camera.");
            return;
        }

        _model = ModelLoader.Load(modelAsset);
        _worker = WorkerFactory.CreateWorker(WorkerFactory.Type.ComputePrecompiled, _model);

        _rt = new RenderTexture(inputSize, inputSize, 24, RenderTextureFormat.ARGB32);
        _rt.Create();
        sourceCamera.targetTexture = _rt;

        if (_cameraFeed != null)
            _cameraFeed.texture = _rt;

        _cameraOnThisObject = GetComponent<Camera>();
        if (_cameraOnThisObject != sourceCamera)
            Debug.LogWarning(
                "ImageNetClassifier: attach this script to the same GameObject as sourceCamera "
                    + "so the view is presented and inference runs after the camera renders."
            );
    }

    void ConfigureScene()
    {
        Lab2SceneRuntime.EnsureEventSystem();
        Lab2SceneRuntime.EnsureGameViewClearCamera();

        if (sourceCamera == null)
            sourceCamera = GetComponent<Camera>() ?? Camera.main;

        Canvas canvas = null;
        if (resultText == null)
        {
            canvas = Lab2SceneRuntime.CreateOverlayCanvas("Lab2_ImageNet_Canvas");
            resultText = Lab2SceneRuntime.CreateCornerText(
                canvas,
                "ResultText",
                TextAnchor.UpperLeft
            );
        }
        else
            canvas = resultText.canvas;

        if (canvas != null)
            _cameraFeed = Lab2SceneRuntime.EnsureCameraFeedDisplay(canvas);

        if (spawnDemoObjects && GameObject.Find("Lab2_DemoFloor") == null)
            SpawnDemoWorld();
    }

    void SpawnDemoWorld()
    {
        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "Lab2_DemoFloor";
        floor.transform.position = new Vector3(0f, 0f, 0f);
        floor.transform.localScale = new Vector3(2f, 1f, 2f);
        ApplyRandomColor(floor, new Color(0.35f, 0.35f, 0.38f));

        var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
        cube.name = "Lab2_DemoCube";
        cube.transform.position = new Vector3(-2.5f, 0.5f, 2f);
        ApplyRandomColor(cube, new Color(0.7f, 0.45f, 0.2f));

        var sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sphere.name = "Lab2_DemoSphere";
        sphere.transform.position = new Vector3(2.5f, 0.5f, 2f);
        ApplyRandomColor(sphere, new Color(0.2f, 0.55f, 0.75f));

        if (sourceCamera != null)
        {
            sourceCamera.transform.position = new Vector3(0f, 1.6f, -8f);
            sourceCamera.transform.LookAt(new Vector3(0f, 0.5f, 2f));
        }
    }

    static void ApplyRandomColor(GameObject go, Color color)
    {
        var mr = go.GetComponent<MeshRenderer>();
        if (mr == null)
            return;
        var shader = Shader.Find("Standard");
        var mat = shader != null ? new Material(shader) : new Material(Shader.Find("Unlit/Color"));
        mat.color = color;
        mr.sharedMaterial = mat;
    }

    void OnPostRender()
    {
        if (_worker == null || _rt == null || resultText == null || _labels == null)
            return;
        if (_cameraOnThisObject == null || _cameraOnThisObject != sourceCamera)
            return;

        using (var input = new Tensor(_rt, 3))
        {
            _worker.Execute(input);
            var output = _worker.PeekOutput();
            float[] logits = output.AsFloats();

            float maxLogit = logits.Max();
            float[] exps = logits.Select(v => Mathf.Exp(v - maxLogit)).ToArray();
            float sumExp = exps.Sum();
            float[] probs = exps.Select(e => e / sumExp).ToArray();

            var topIndices = probs
                .Select((p, i) => (prob: p, idx: i))
                .OrderByDescending(t => t.prob)
                .Take(topK)
                .ToArray();

            var lines = topIndices.Select(
                t =>
                    (t.idx < _labels.Length ? _labels[t.idx] : $"class_{t.idx}")
                    + $": {t.prob:P1}"
            );

            resultText.text = string.Join("\n", lines);
        }
    }

    void OnDestroy()
    {
        _worker?.Dispose();
        if (_rt != null)
        {
            if (sourceCamera != null)
                sourceCamera.targetTexture = null;
            _rt.Release();
        }
    }
}
