using UnityEngine;
using UnityEngine.UI;
using Unity.Barracuda;

public class CatSegmenter : MonoBehaviour
{
    [Header("Model")]
    public NNModel modelAsset;
    [Tooltip("Used when modelAsset is null; path under Resources/ without extension")]
    [SerializeField] string resourcesModelPath = "NNModels/cat_segmentation";

    [Header("Scene")]
    public bool autoConfigureScene = true;
    [Tooltip("If false, use world image planes (FPV scene) instead of spawning a demo quad.")]
    public bool spawnDemoDisplayQuad = false;
    public Texture2D testImageTexture;

    [Header("Camera")]
    public Camera sourceCamera;
    public int inputSize = 128;

    [Header("UI")]
    public RawImage inputDisplay;
    public RawImage overlayDisplay;

    [Header("Overlay")]
    public Color foregroundColor = new Color(0f, 1f, 0f, 0.5f);
    [Tooltip("Tensor y=0 is top-of-image; Unity Texture2D row 0 is bottom. Turn off if mask looks upside-down.")]
    [SerializeField] bool flipMaskVertically = true;

    Model _model;
    IWorker _worker;
    RenderTexture _rt;
    Texture2D _maskTex;
    Camera _cameraOnThisObject;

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
            if (inputDisplay != null)
                inputDisplay.color = Color.gray;
            return;
        }

        if (sourceCamera == null)
        {
            Debug.LogError("CatSegmenter: no Camera.");
            return;
        }

        _model = ModelLoader.Load(modelAsset);
        _worker = WorkerFactory.CreateWorker(WorkerFactory.Type.ComputePrecompiled, _model);

        _rt = new RenderTexture(inputSize, inputSize, 24, RenderTextureFormat.ARGB32);
        _rt.Create();
        sourceCamera.targetTexture = _rt;

        _maskTex = new Texture2D(inputSize, inputSize, TextureFormat.RGBA32, false);

        if (inputDisplay != null)
            inputDisplay.texture = _rt;

        _cameraOnThisObject = GetComponent<Camera>();
        if (_cameraOnThisObject != sourceCamera)
            Debug.LogWarning(
                "CatSegmenter: attach this script to the same GameObject as sourceCamera "
                    + "so the view is presented and inference runs after the camera renders."
            );
    }

    void ConfigureScene()
    {
        Lab2SceneRuntime.EnsureEventSystem();
        Lab2SceneRuntime.EnsureGameViewClearCamera();

        if (sourceCamera == null)
            sourceCamera = Camera.main;

        if (inputDisplay == null || overlayDisplay == null)
        {
            var canvas = Lab2SceneRuntime.CreateOverlayCanvas("Lab2_Seg_Canvas");
            inputDisplay = Lab2SceneRuntime.CreateFullscreenRawImage(canvas.transform, "InputRaw");
            overlayDisplay = Lab2SceneRuntime.CreateFullscreenRawImage(canvas.transform, "OverlayRaw");
            inputDisplay.raycastTarget = false;
            overlayDisplay.raycastTarget = false;
            inputDisplay.transform.SetAsFirstSibling();
            overlayDisplay.transform.SetAsLastSibling();
        }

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
        if (_worker == null || _rt == null || _maskTex == null)
            return;
        if (_cameraOnThisObject == null || _cameraOnThisObject != sourceCamera)
            return;

        using (var input = new Tensor(_rt, 3))
        {
            _worker.Execute(input);
            var output = _worker.PeekOutput();

            var pixels = new Color32[inputSize * inputSize];
            byte fgR = (byte)(foregroundColor.r * 255);
            byte fgG = (byte)(foregroundColor.g * 255);
            byte fgB = (byte)(foregroundColor.b * 255);
            byte fgA = (byte)(foregroundColor.a * 255);

            // Barracuda tensors are NHWC [batch, height, width, channels], not ONNX NCHW.
            // Texture2D row 0 = bottom; tensor y usually increases downward from image top — flip when needed.
            for (int y = 0; y < inputSize; y++)
            {
                for (int x = 0; x < inputSize; x++)
                {
                    float bg = output[0, y, x, 0];
                    float fg = output[0, y, x, 1];
                    int row = flipMaskVertically ? inputSize - 1 - y : y;
                    int idx = row * inputSize + x;
                    if (fg > bg)
                        pixels[idx] = new Color32(fgR, fgG, fgB, fgA);
                    else
                        pixels[idx] = new Color32(0, 0, 0, 0);
                }
            }

            _maskTex.SetPixels32(pixels);
            _maskTex.Apply();

            if (overlayDisplay != null)
                overlayDisplay.texture = _maskTex;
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
        if (_maskTex != null)
            Destroy(_maskTex);
    }
}
