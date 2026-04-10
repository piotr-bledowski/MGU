using UnityEngine;

public class CameraController : MonoBehaviour
{
    public float moveSpeed = 5f;
    public float lookSpeed = 2f;

    float _pitch;
    float _yaw;

    void Start()
    {
        Vector3 euler = transform.eulerAngles;
        _yaw = euler.y;
        _pitch = euler.x;
        Cursor.lockState = CursorLockMode.Locked;
    }

    void Update()
    {
        // Look
        _yaw += Input.GetAxis("Mouse X") * lookSpeed;
        _pitch -= Input.GetAxis("Mouse Y") * lookSpeed;
        _pitch = Mathf.Clamp(_pitch, -90f, 90f);
        transform.eulerAngles = new Vector3(_pitch, _yaw, 0f);

        // Move
        float h = Input.GetAxis("Horizontal");
        float v = Input.GetAxis("Vertical");
        float up = 0f;
        if (Input.GetKey(KeyCode.E)) up = 1f;
        if (Input.GetKey(KeyCode.Q)) up = -1f;

        Vector3 move = transform.right * h + transform.forward * v + Vector3.up * up;
        transform.position += move * moveSpeed * Time.deltaTime;

        // Unlock cursor with Escape
        if (Input.GetKeyDown(KeyCode.Escape))
            Cursor.lockState = Cursor.lockState == CursorLockMode.Locked
                ? CursorLockMode.None
                : CursorLockMode.Locked;
    }
}
