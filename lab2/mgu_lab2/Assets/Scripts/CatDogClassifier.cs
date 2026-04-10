using UnityEngine;
using UnityEngine.UI;
using Unity.Barracuda;

public class CatDogClassifier : MonoBehaviour
{
    [Header("Model")]
    public NNModel modelAsset;
    [Tooltip("Used when modelAsset is null; path under Resources/ without extension")]
    [SerializeField] string resourcesModelPath = "NNModels/cat_dog_classifier";

    [Header("Scene")]
    public bool autoConfigureScene = true;
    [Tooltip("If false, use world image planes (FPV scene) instead of spawning a demo quad.")]
    public bool spawnDemoDisplayQuad = false;
    public Texture2D testImageTexture;

    [Header("Camera")]
    public Camera sourceCamera;
    public int inputSize = 224;

    [Header("UI")]
    public Text resultText;

    static readonly string[] Labels = { "cat", "dog" };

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
            sourceCamera = Camera.main;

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
            Debug.LogError("CatDogClassifier: no Camera (assign sourceCamera or tag Main Camera).");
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
                "CatDogClassifier: attach this script to the same GameObject as sourceCamera "
                    + "so the view is presented and inference runs after the camera renders."
            );
    }

    void ConfigureScene()
    {
        Lab2SceneRuntime.EnsureEventSystem();
        Lab2SceneRuntime.EnsureGameViewClearCamera();

        if (sourceCamera == null)
            sourceCamera = Camera.main;

        Canvas canvas = null;
        if (resultText == null)
        {
            canvas = Lab2SceneRuntime.CreateOverlayCanvas("Lab2_CatDog_Canvas");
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

        if (spawnDemoDisplayQuad)
            EnsureDisplayQuad();
    }

    void EnsureDisplayQuad()
    {
        if (!spawnDemoDisplayQuad)
            return;
        if (GameObject.Find("Lab2_DisplayQuad") != null)
            return;

        var quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        quad.name = "Lab2_DisplayQuad";
        quad.transform.SetPositionAndRotation(
            new Vector3(0f, 1f, 0f),
            Quaternion.Euler(0f, 180f, 0f)
        );
        quad.transform.localScale = new Vector3(4f, 4f, 1f);

        var mr = quad.GetComponent<MeshRenderer>();
        var shader = Shader.Find("Standard");
        var mat = shader != null ? new Material(shader) : new Material(Shader.Find("Unlit/Texture"));
        if (testImageTexture != null)
            mat.mainTexture = testImageTexture;
        else
            mat.color = new Color(0.65f, 0.65f, 0.7f);
        mr.sharedMaterial = mat;

        if (sourceCamera != null)
        {
            sourceCamera.transform.position = new Vector3(0f, 1f, -5f);
            sourceCamera.transform.LookAt(new Vector3(0f, 1f, 0f));
        }
    }

    void OnPostRender()
    {
        if (_worker == null || _rt == null || resultText == null)
            return;
        if (_cameraOnThisObject == null || _cameraOnThisObject != sourceCamera)
            return;

        using (var input = new Tensor(_rt, 3))
        {
            _worker.Execute(input);
            var output = _worker.PeekOutput();

            float maxVal = float.MinValue;
            int maxIdx = 0;
            for (int i = 0; i < output.length; i++)
            {
                if (output[i] > maxVal)
                {
                    maxVal = output[i];
                    maxIdx = i;
                }
            }

            float sum = 0f;
            for (int i = 0; i < output.length; i++)
                sum += Mathf.Exp(output[i] - maxVal);
            float confidence = Mathf.Exp(output[maxIdx] - maxVal) / sum;

            resultText.text = $"{Labels[maxIdx]}: {confidence:P1}";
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
