using UnityEngine;

[RequireComponent(typeof(CharacterController))]
public class PlayerFpvController : MonoBehaviour
{
    public float moveSpeed = 5f;
    public float lookSpeed = 2f;
    public float eyeHeight = 0.6f;
    [Tooltip("Vertical speed applied when pressing Jump (Space / Input 'Jump').")]
    public float jumpSpeed = 6.5f;

    public Transform cameraTransform;

    float _pitch;
    float _verticalVelocity;
    CharacterController _cc;

    void Awake()
    {
        _cc = GetComponent<CharacterController>();
        if (cameraTransform == null)
        {
            var cam = GetComponentInChildren<Camera>();
            if (cam != null)
                cameraTransform = cam.transform;
        }
    }

    void Start()
    {
        Cursor.lockState = CursorLockMode.Locked;
    }

    void Update()
    {
        if (cameraTransform == null)
            return;

        float yaw = Input.GetAxis("Mouse X") * lookSpeed;
        _pitch -= Input.GetAxis("Mouse Y") * lookSpeed;
        _pitch = Mathf.Clamp(_pitch, -89f, 89f);

        transform.Rotate(0f, yaw, 0f);
        cameraTransform.localRotation = Quaternion.Euler(_pitch, 0f, 0f);

        if (_cc.isGrounded && _verticalVelocity < 0f)
            _verticalVelocity = -2f;

        if (_cc.isGrounded && Input.GetButtonDown("Jump"))
            _verticalVelocity = jumpSpeed;

        _verticalVelocity += Physics.gravity.y * Time.deltaTime;

        float h = Input.GetAxis("Horizontal");
        float v = Input.GetAxis("Vertical");
        Vector3 move =
            transform.right * h + transform.forward * v;
        if (move.sqrMagnitude > 1f)
            move.Normalize();
        move *= moveSpeed * Time.deltaTime;
        move.y = _verticalVelocity * Time.deltaTime;
        _cc.Move(move);

        if (Input.GetKeyDown(KeyCode.Escape))
            Cursor.lockState = Cursor.lockState == CursorLockMode.Locked
                ? CursorLockMode.None
                : CursorLockMode.Locked;
    }
}
