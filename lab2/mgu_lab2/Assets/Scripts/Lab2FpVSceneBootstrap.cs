using UnityEngine;

#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.SceneManagement;
#endif

/// <summary>
/// Builds ground, vertical image planes, FPV player + camera, then attaches the
/// appropriate Barracuda classifier on the camera. Uses ExecuteAlways so the
/// hierarchy is created in Edit Mode (visible before Play) as well as at runtime.
/// </summary>
[ExecuteAlways]
[DisallowMultipleComponent]
public class Lab2FpVSceneBootstrap : MonoBehaviour
{
    public enum Profile
    {
        CatDogClassification = 0,
        CatSegmentation = 1,
        ImageNetClassification = 2
    }

    public Profile sceneProfile = Profile.CatDogClassification;

    [Tooltip("Optional placeholder texture for the vertical planes (assign your cat/dog/ImageNet textures in the editor).")]
    public Texture2D planeTextureA;
    public Texture2D planeTextureB;

    [SerializeField] Vector3 playerSpawnPosition = new Vector3(0f, 1f, 0f);

    [Tooltip("Number of vertical image planes placed around the spawn point.")]
    [Min(1)] public int imagePlaneCount = 10;

    [Tooltip("Horizontal distance from spawn (XZ) to each plane.")]
    public float imagePlaneRadius = 20f;

    [Tooltip("World Y position of plane centers.")]
    public float imagePlaneHeight = 2f;

    bool _building;

    void OnEnable()
    {
        if (!gameObject.scene.IsValid())
            return;
        if (_building)
            return;
        _building = true;
        try
        {
            BuildWorld();
        }
        finally
        {
            _building = false;
        }
    }

    void BuildWorld()
    {
        Lab2SceneRuntime.EnsureGameViewClearCamera();
        RemoveLegacyMainCameraIfAny();
        BuildGround();
        BuildVerticalImagePlanes();
        var cam = BuildPlayerWithFpvCamera();
        AttachClassifier(cam);
#if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            EditorUtility.SetDirty(gameObject);
            if (gameObject.scene.IsValid())
                EditorSceneManager.MarkSceneDirty(gameObject.scene);
        }
#endif
    }

    void RemoveLegacyMainCameraIfAny()
    {
        var old = GameObject.FindGameObjectWithTag("MainCamera");
        if (old == null || old.GetComponentInParent<PlayerFpvController>() != null)
            return;
        DestroyObject(old);
    }

    static void DestroyObject(Object obj)
    {
        if (obj == null)
            return;
#if UNITY_EDITOR
        if (!Application.isPlaying)
        {
            DestroyImmediate(obj);
            return;
        }
#endif
        Destroy(obj);
    }

    void BuildGround()
    {
        if (GameObject.Find("Lab2_Ground") != null)
            return;

        var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.name = "Lab2_Ground";
        ground.transform.position = Vector3.zero;
        ground.transform.localScale = new Vector3(12f, 1f, 12f);
        var mr = ground.GetComponent<MeshRenderer>();
        var mat = new Material(Shader.Find("Standard"));
        mat.color = new Color(0.22f, 0.42f, 0.18f);
        mr.sharedMaterial = mat;
    }

    void BuildVerticalImagePlanes()
    {
        DestroyLegacyImagePlanes();

        int count = Mathf.Max(1, imagePlaneCount);
        var centerXZ = new Vector3(playerSpawnPosition.x, 0f, playerSpawnPosition.z);
        Vector3 lookTarget = playerSpawnPosition + Vector3.up * 0.6f;

        for (int i = 0; i < count; i++)
        {
            float angleDeg = i * (360f / count);
            float rad = angleDeg * Mathf.Deg2Rad;
            Vector3 pos = centerXZ
                + new Vector3(
                    Mathf.Sin(rad) * imagePlaneRadius,
                    imagePlaneHeight,
                    Mathf.Cos(rad) * imagePlaneRadius
                );
            var tex = i % 2 == 0 ? planeTextureA : planeTextureB;
            CreateVerticalPlane($"Lab2_ImagePlane_{i:00}", pos, lookTarget, tex);
        }
    }

    static void DestroyLegacyImagePlanes()
    {
        DestroyPlaneIfExists("Lab2_ImagePlane_A");
        DestroyPlaneIfExists("Lab2_ImagePlane_B");
    }

    static void DestroyPlaneIfExists(string objectName)
    {
        var go = GameObject.Find(objectName);
        if (go != null)
            DestroyObject(go);
    }

    void CreateVerticalPlane(string objectName, Vector3 position, Vector3 lookTarget, Texture2D tex)
    {
        if (GameObject.Find(objectName) != null)
            return;

        var go = GameObject.CreatePrimitive(PrimitiveType.Quad);
        go.name = objectName;
        go.transform.position = position;
        go.transform.localScale = new Vector3(5f, 3.5f, 1f);

        // Quad mesh is visible from negative local Z; forward (+Z) must point *away* from the player
        // so the textured side faces toward the spawn. dir = plane -> player, so use -dir for LookRotation.
        Vector3 dir = lookTarget - position;
        dir.y = 0f;
        if (dir.sqrMagnitude > 0.0001f)
            go.transform.rotation = Quaternion.LookRotation(-dir.normalized);
        else
            go.transform.rotation = Quaternion.identity;

        var mr = go.GetComponent<MeshRenderer>();
        var mat = new Material(Shader.Find("Standard"));
        if (tex != null)
            mat.mainTexture = tex;
        else
            mat.color = new Color(0.55f, 0.55f, 0.58f);
        mr.sharedMaterial = mat;
    }

    Camera BuildPlayerWithFpvCamera()
    {
        var player = GameObject.Find("Lab2_Player");
        if (player == null)
        {
            player = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            player.name = "Lab2_Player";
            player.transform.position = playerSpawnPosition;
            DestroyObject(player.GetComponent<CapsuleCollider>());
            var cc = player.AddComponent<CharacterController>();
            cc.height = 2f;
            cc.radius = 0.45f;
            cc.center = new Vector3(0f, 1f, 0f);
            var fpv = player.AddComponent<PlayerFpvController>();
            var camGo = new GameObject("FPV_Camera");
            camGo.transform.SetParent(player.transform, false);
            camGo.transform.localPosition = new Vector3(0f, 0.6f, 0f);
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            camGo.AddComponent<AudioListener>();
            fpv.cameraTransform = camGo.transform;
            return cam;
        }

        var existingCam = player.GetComponentInChildren<Camera>();
        if (existingCam == null)
            Debug.LogError("Lab2_Player has no FPV camera child.");
        return existingCam;
    }

    void AttachClassifier(Camera cam)
    {
        if (cam == null)
        {
            Debug.LogError("Lab2FpVSceneBootstrap: no camera.");
            return;
        }

        var go = cam.gameObject;

        switch (sceneProfile)
        {
            case Profile.CatDogClassification:
                if (go.GetComponent<CatDogClassifier>() != null)
                    return;
                var cd = go.AddComponent<CatDogClassifier>();
                cd.sourceCamera = cam;
                cd.autoConfigureScene = true;
                cd.spawnDemoDisplayQuad = false;
                break;
            case Profile.CatSegmentation:
                if (go.GetComponent<CatSegmenter>() != null)
                    return;
                var seg = go.AddComponent<CatSegmenter>();
                seg.sourceCamera = cam;
                seg.autoConfigureScene = true;
                seg.spawnDemoDisplayQuad = false;
                break;
            case Profile.ImageNetClassification:
                if (go.GetComponent<ImageNetClassifier>() != null)
                    return;
                var im = go.AddComponent<ImageNetClassifier>();
                im.sourceCamera = cam;
                im.autoConfigureScene = true;
                im.spawnDemoObjects = false;
                break;
        }
    }
}
