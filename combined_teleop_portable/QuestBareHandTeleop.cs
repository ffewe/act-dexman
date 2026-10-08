using System;
using System.Collections;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.Serialization;
using UnityEngine.EventSystems;
using UnityEngine.UI;

/// <summary>
/// Quest 3 hand/controller replacement for DexmoBodyTrackingServer.
///
/// Wrist packets stay byte-for-byte compatible with teleop3.py. Finger packets
/// use a separate, versioned UDP protocol consumed by bare_hand_combined_teleop.py.
/// Add this component instead of DexmoBodyTrackingServer; do not run both.
/// </summary>
public class QuestBareHandTeleop : MonoBehaviour
{
    public enum ControllerFaceButton
    {
        Primary,
        Secondary,
        Either,
    }

    private const byte FingerProtocolVersion = 1;
    private const int PosePacketSize = 7 * sizeof(float);
    private const int FingerPacketSize = 8 + 6 * sizeof(float);

    [Header("Meta Tracking Components")]
    public OVRSkeleton bodySkeleton;
    public OVRHand leftHand;
    public OVRSkeleton leftHandSkeleton;
    public OVRHand rightHand;
    public OVRSkeleton rightHandSkeleton;
    public bool enableLeft = true;
    public bool enableRight = true;
    [Tooltip("Reject low-confidence hand frames. Recommended for robot control.")]
    public bool requireHighConfidence = true;

    [Header("Controller Input")]
    [Tooltip("Use Touch controller poses/triggers instead of bare-hand wrist/finger tracking.")]
    public bool useControllerInput = true;
    public OVRCameraRig cameraRig;
    [Tooltip("Optional pose overrides. Leave empty to use OVRCameraRig controller anchors.")]
    public Transform leftControllerPoseOverride;
    public Transform rightControllerPoseOverride;
    public Vector3 leftControllerPositionOffset = Vector3.zero;
    public Vector3 rightControllerPositionOffset = Vector3.zero;
    public Vector3 leftControllerRotationOffsetEuler = Vector3.zero;
    public Vector3 rightControllerRotationOffsetEuler = Vector3.zero;
    [Header("Controller Motion Scaling")]
    [Tooltip("Translation and rotation gain with the index trigger released.")]
    [Min(0f)] public float movementScaleTriggerReleased = 1f;
    [Tooltip("Translation and rotation gain with the index trigger fully pressed.")]
    [Min(0f)] public float movementScaleTriggerPressed = 0.2f;
    [Tooltip("Maps normalized index-trigger travel to the two motion scales.")]
    public AnimationCurve movementScaleCurve = AnimationCurve.EaseInOut(0f, 0f, 1f, 1f);
    [Range(0f, 1f)] public float indexTriggerOpenValue = 0.05f;
    [Range(0f, 1f)] public float indexTriggerClosedValue = 0.95f;
    [Header("Controller Hand Buttons")]
    [Tooltip("Left hand: Primary is X, Secondary is Y, Either accepts X or Y.")]
    public ControllerFaceButton leftHandButton = ControllerFaceButton.Primary;
    [Tooltip("Right hand: Primary is A, Secondary is B, Either accepts A or B.")]
    public ControllerFaceButton rightHandButton = ControllerFaceButton.Primary;
    [Tooltip("Finger command sent when a controller hand is toggled open.")]
    [Range(0f, 90f)] public float controllerHandOpenAngle = 0f;
    [Tooltip("Finger command sent when a controller hand is toggled closed.")]
    [Range(0f, 90f)] public float controllerHandClosedAngle = 90f;
    [Tooltip("Grip value required to start teleoperation.")]
    [FormerlySerializedAs("gripToggleThreshold")]
    [Range(0f, 1f)] public float gripPressThreshold = 0.8f;
    [Tooltip("Teleoperation stops when the required grip value falls below this threshold.")]
    [Range(0f, 1f)] public float gripReleaseThreshold = 0.2f;
    [Tooltip("Require every enabled controller grip to remain held during teleoperation.")]
    public bool requireBothGripTriggers = true;
    [Tooltip("Each controller grip starts and stops only its corresponding arm.")]
    public bool independentControllerGripStart = true;

    [Header("Network Ports")]
    public int leftPosePort = 5005;
    public int rightPosePort = 5006;
    public int leftFingerPort = 5015;
    public int rightFingerPort = 5016;
    [Tooltip("UDP port used to ask the Python recorder to save or discard a session.")]
    public int recordDecisionPort = 5017;
    [Min(1)] public int targetSampleRate = 72;
    [Tooltip("Disable Unity VSync so pose packets are published at targetSampleRate instead of waiting for a render refresh.")]
    public bool disableVSyncForTeleoperation = true;

    [Header("Wrist Tool-frame Calibration")]
    [Tooltip("Offset in the tracked wrist's local frame, in metres.")]
    public Vector3 leftWristPositionOffset = Vector3.zero;
    public Vector3 rightWristPositionOffset = Vector3.zero;
    [Tooltip("Euler rotation from the Quest wrist frame to the desired robot tool frame.")]
    public Vector3 leftWristRotationOffsetEuler = Vector3.zero;
    public Vector3 rightWristRotationOffsetEuler = Vector3.zero;

    [Header("Finger Calibration (human joint-angle sums)")]
    public float indexOpenAngle = 15f;
    public float indexClosedAngle = 210f;
    public float middleOpenAngle = 15f;
    public float middleClosedAngle = 210f;
    public float ringOpenAngle = 15f;
    public float ringClosedAngle = 210f;
    public float pinkyOpenAngle = 15f;
    public float pinkyClosedAngle = 210f;
    public float thumbBendOpenAngle = 10f;
    public float thumbBendClosedAngle = 120f;
    [Tooltip("Thumb/index spread angle treated as zero thumb rotation.")]
    public float thumbRotationOpenAngle = 65f;
    [Tooltip("Thumb/index spread angle treated as maximum thumb rotation.")]
    public float thumbRotationClosedAngle = 20f;
    [Range(0f, 90f)] public float robotOpenAngle = 0f;
    [Range(0f, 90f)] public float robotClosedAngle = 90f;

    [Header("Activation Gesture")]
    [Tooltip("Hold index pinch on every enabled hand, then release, to start or stop.")]
    public float holdTimeRequired = 1.5f;
    public float maxGestureDuration = 4f;
    public float preparationDelay = 2f;

    [Header("Reference Calibration")]
    [Min(1)] public int referenceCalibrationSamples = 10;
    public float referenceMaxPositionDeviation = 0.05f;
    public float referenceMaxAngularDeviation = 10f;
    public float referenceCalibrationTimeout = 5f;
    public float trackingOriginJumpDistance = 0.15f;
    public float trackingOriginJumpAngle = 15f;

    [Header("Tracking Validation")]
    [Min(1)] public int stableSamplesRequired = 5;
    public float maxTrackingSpeed = 3f;
    public float maxTrackingAngularSpeed = 1080f;
    public float maxTrackingSampleGap = 0.1f;

    [Header("Smoothing")]
    [Tooltip("Exponential response frequency. Higher values follow more quickly; 0 disables smoothing.")]
    public float positionResponse = 30f;
    public float rotationResponse = 30f;
    public float fingerResponse = 30f;

    [Header("Status")]
    [Tooltip("Show uncalibrated human curl sums for per-finger calibration.")]
    public bool showFingerDebug = true;
    [Min(0.05f)] public float fingerDebugRefreshInterval = 0.1f;
    public TextMeshProUGUI debugText;

    [Header("Recording Decision UI")]
    [Tooltip("Optional scene button. If unset, runtime UI is created for controller ray clicks.")]
    public Button saveRecordingButton;
    [Tooltip("Optional scene button. If unset, runtime UI is created for controller ray clicks.")]
    public Button discardRecordingButton;
    [Tooltip("Index-trigger value required for the recording decision shortcut.")]
    [Range(0f, 1f)] public float recordingDecisionTriggerThreshold = 0.8f;

    private sealed class UdpStream
    {
        public UdpClient socket;
        public IPEndPoint client;
        public readonly int port;
        public ulong packetsSent;

        public UdpStream(int streamPort)
        {
            port = streamPort;
        }
    }

    private sealed class HandRuntime
    {
        public readonly bool isRight;
        public OVRHand hand;
        public OVRSkeleton skeleton;
        public readonly Dictionary<OVRSkeleton.BoneId, Transform> bones =
            new Dictionary<OVRSkeleton.BoneId, Transform>();
        public int cachedBoneCount = -1;

        public bool hasPrevious;
        public bool trackingReady;
        public int stableCount;
        public double previousTime;
        public Vector3 previousPosition;
        public Quaternion previousRotation;

        public bool filterReady;
        public double filterTime;
        public Vector3 filteredPosition;
        public Quaternion filteredRotation;
        public bool relativePoseReady;
        public bool mappedPositionReady;
        public bool mappedRotationReady;
        public Vector3 previousMappedPosition;
        public Quaternion previousMappedRotation;
        public Vector3 scaledPosition;
        public Quaternion scaledRotation;
        public bool controllerHandClosed;
        public bool controllerHandButtonWasPressed;
        public bool controllerGripHeld;
        public bool controllerControlActive;
        public readonly float[] humanFingerAngles = new float[6];
        public readonly float[] rawFingers = new float[6];
        public readonly float[] filteredFingers = new float[6];
        public readonly float[] poseValues = new float[7];
        public bool valid;

        public HandRuntime(bool right)
        {
            isRight = right;
        }

        public void ResetTracking(bool resetRelativePose = true)
        {
            hasPrevious = false;
            trackingReady = false;
            stableCount = 0;
            filterReady = false;
            mappedPositionReady = false;
            mappedRotationReady = false;
            if (resetRelativePose)
            {
                relativePoseReady = false;
                previousMappedPosition = Vector3.zero;
                previousMappedRotation = Quaternion.identity;
                scaledPosition = Vector3.zero;
                scaledRotation = Quaternion.identity;
                controllerHandClosed = false;
                controllerHandButtonWasPressed = false;
            }
            valid = false;
        }
    }

    private static readonly OVRSkeleton.BoneId[] OvrThumbBendChain =
    {
        OVRSkeleton.BoneId.Hand_Thumb0,
        OVRSkeleton.BoneId.Hand_Thumb1,
        OVRSkeleton.BoneId.Hand_Thumb2,
        OVRSkeleton.BoneId.Hand_Thumb3,
        OVRSkeleton.BoneId.Hand_ThumbTip,
    };

    private static readonly OVRSkeleton.BoneId[] OvrIndexBendChain =
    {
        OVRSkeleton.BoneId.Hand_WristRoot,
        OVRSkeleton.BoneId.Hand_Index1,
        OVRSkeleton.BoneId.Hand_Index2,
        OVRSkeleton.BoneId.Hand_Index3,
        OVRSkeleton.BoneId.Hand_IndexTip,
    };

    private static readonly OVRSkeleton.BoneId[] OvrMiddleBendChain =
    {
        OVRSkeleton.BoneId.Hand_WristRoot,
        OVRSkeleton.BoneId.Hand_Middle1,
        OVRSkeleton.BoneId.Hand_Middle2,
        OVRSkeleton.BoneId.Hand_Middle3,
        OVRSkeleton.BoneId.Hand_MiddleTip,
    };

    private static readonly OVRSkeleton.BoneId[] OvrRingBendChain =
    {
        OVRSkeleton.BoneId.Hand_WristRoot,
        OVRSkeleton.BoneId.Hand_Ring1,
        OVRSkeleton.BoneId.Hand_Ring2,
        OVRSkeleton.BoneId.Hand_Ring3,
        OVRSkeleton.BoneId.Hand_RingTip,
    };

    private static readonly OVRSkeleton.BoneId[] OvrPinkyBendChain =
    {
        OVRSkeleton.BoneId.Hand_WristRoot,
        OVRSkeleton.BoneId.Hand_Pinky0,
        OVRSkeleton.BoneId.Hand_Pinky1,
        OVRSkeleton.BoneId.Hand_Pinky2,
        OVRSkeleton.BoneId.Hand_Pinky3,
        OVRSkeleton.BoneId.Hand_PinkyTip,
    };

    private static readonly OVRSkeleton.BoneId[] XrThumbBendChain =
    {
        OVRSkeleton.BoneId.XRHand_ThumbMetacarpal,
        OVRSkeleton.BoneId.XRHand_ThumbProximal,
        OVRSkeleton.BoneId.XRHand_ThumbDistal,
        OVRSkeleton.BoneId.XRHand_ThumbTip,
    };

    private static readonly OVRSkeleton.BoneId[] XrIndexBendChain =
    {
        OVRSkeleton.BoneId.XRHand_IndexMetacarpal,
        OVRSkeleton.BoneId.XRHand_IndexProximal,
        OVRSkeleton.BoneId.XRHand_IndexIntermediate,
        OVRSkeleton.BoneId.XRHand_IndexDistal,
        OVRSkeleton.BoneId.XRHand_IndexTip,
    };

    private static readonly OVRSkeleton.BoneId[] XrMiddleBendChain =
    {
        OVRSkeleton.BoneId.XRHand_MiddleMetacarpal,
        OVRSkeleton.BoneId.XRHand_MiddleProximal,
        OVRSkeleton.BoneId.XRHand_MiddleIntermediate,
        OVRSkeleton.BoneId.XRHand_MiddleDistal,
        OVRSkeleton.BoneId.XRHand_MiddleTip,
    };

    private static readonly OVRSkeleton.BoneId[] XrRingBendChain =
    {
        OVRSkeleton.BoneId.XRHand_RingMetacarpal,
        OVRSkeleton.BoneId.XRHand_RingProximal,
        OVRSkeleton.BoneId.XRHand_RingIntermediate,
        OVRSkeleton.BoneId.XRHand_RingDistal,
        OVRSkeleton.BoneId.XRHand_RingTip,
    };

    private static readonly OVRSkeleton.BoneId[] XrPinkyBendChain =
    {
        OVRSkeleton.BoneId.XRHand_LittleMetacarpal,
        OVRSkeleton.BoneId.XRHand_LittleProximal,
        OVRSkeleton.BoneId.XRHand_LittleIntermediate,
        OVRSkeleton.BoneId.XRHand_LittleDistal,
        OVRSkeleton.BoneId.XRHand_LittleTip,
    };

    private readonly HandRuntime leftRuntime = new HandRuntime(false);
    private readonly HandRuntime rightRuntime = new HandRuntime(true);
    private UdpStream leftPoseStream;
    private UdpStream rightPoseStream;
    private UdpStream leftFingerStream;
    private UdpStream rightFingerStream;
    private UdpStream recordDecisionStream;
    private bool leftTeleopReady;
    private bool rightTeleopReady;
    private readonly byte[] leftPoseBuffer = new byte[PosePacketSize];
    private readonly byte[] rightPoseBuffer = new byte[PosePacketSize];
    private readonly byte[] leftFingerBuffer = new byte[FingerPacketSize];
    private readonly byte[] rightFingerBuffer = new byte[FingerPacketSize];

    private Transform chest;
    private bool captureActive;
    private bool countingDown;
    private bool gestureCharged;
    private float gestureHoldTime;
    private bool controllerGripHeld;
    private bool activationRequiresRelease;
    private bool hasReference;
    private Vector3 referencePosition;
    private Quaternion referenceRotation;
    private bool hasReferenceContinuity;
    private Vector3 previousReferencePosition;
    private Quaternion previousReferenceRotation;
    private double nextSendTime;
    private double sendInterval;
    private double nextStatusTime;
    private bool recordingDecisionPromptVisible;
    private string recordingDecisionMessage;
    private int recordingDecisionSequence;
    private int activeRecordingDecisionSequence;
    private double nextRecordingDecisionSendTime;
    private GameObject generatedRecordingDecisionUi;
    private Canvas recordingDecisionCanvas;
    private Text recordingDecisionDurationText;
    private bool recordingSaveTriggerWasPressed;
    private bool recordingDiscardTriggerWasPressed;
    private double captureStartTime;
    private double completedCaptureDuration;

    private void Start()
    {
        if (!BitConverter.IsLittleEndian)
        {
            enabled = false;
            SetStatus("<color=red>Little-endian CPU required</color>");
            return;
        }

        Application.targetFrameRate = targetSampleRate;
        if (disableVSyncForTeleoperation)
            QualitySettings.vSyncCount = 0;
        sendInterval = 1.0 / Mathf.Max(1, targetSampleRate);
        nextSendTime = Time.unscaledTimeAsDouble;

        leftRuntime.hand = leftHand;
        leftRuntime.skeleton = leftHandSkeleton;
        rightRuntime.hand = rightHand;
        rightRuntime.skeleton = rightHandSkeleton;
        if (useControllerInput && cameraRig == null)
            cameraRig = FindFirstObjectByType<OVRCameraRig>();

        leftPoseStream = OpenStream(leftPosePort);
        rightPoseStream = OpenStream(rightPosePort);
        leftFingerStream = OpenStream(leftFingerPort);
        rightFingerStream = OpenStream(rightFingerPort);
        // Python owns recordDecisionPort. Unity uses an ephemeral local port
        // and sends decisions to Python's fixed UDP endpoint.
        recordDecisionStream = OpenStream(0);
        if (recordDecisionStream != null && recordDecisionStream.socket != null)
            recordDecisionStream.client = new IPEndPoint(
                IPAddress.Loopback, recordDecisionPort);
        InitializeFingerHeader(leftFingerBuffer, false);
        InitializeFingerHeader(rightFingerBuffer, true);
        SetupRecordingDecisionUi();
        SetIdleStatus();
    }

    private UdpStream OpenStream(int port)
    {
        UdpStream stream = new UdpStream(port);
        try
        {
            stream.socket = new UdpClient(port);
            stream.socket.Client.Blocking = false;
        }
        catch (SocketException exception)
        {
            Debug.LogError("QuestBareHandTeleop could not bind UDP " + port + ": " + exception.Message);
        }
        return stream;
    }

    private void Update()
    {
        PollHandshake(leftPoseStream);
        PollHandshake(rightPoseStream);
        PollHandshake(leftFingerStream);
        PollHandshake(rightFingerStream);
        PollRecordingDecisionResponses();
        UpdateActivationGesture();
        UpdateRecordingDecisionTriggerInput();
    }

    private void LateUpdate()
    {
        double now = Time.unscaledTimeAsDouble;
        if (captureActive)
        {
            SetStatus("<color=green>CONTROL ACTIVE</color>\nDuration: " +
                      FormatDuration(now - captureStartTime));
            if (!ValidateBodyReference())
            {
                ResetAllTracking(false);
            }
            else if (HasTrackingOriginJump())
            {
                StopCapture("<color=red>TRACKING ORIGIN CHANGED</color>");
            }
            else
            {
                if (enableLeft && (!useControllerInput || leftRuntime.controllerControlActive))
                    AcquireOperatorInput(leftRuntime, now);
                if (enableRight && (!useControllerInput || rightRuntime.controllerControlActive))
                    AcquireOperatorInput(rightRuntime, now);
            }
        }
        else if (showFingerDebug && !countingDown && gestureHoldTime <= 0f)
        {
            UpdateIdleFingerDebug(now);
        }

        if (now + 1e-6 < nextSendTime) return;
        if (captureActive) Publish(now);
        nextSendTime += sendInterval;
        if (nextSendTime <= now) nextSendTime = now + sendInterval;
        SendRecordingDecisionMessage(now);
    }

    private void UpdateIdleFingerDebug(double now)
    {
        bool leftValid = enableLeft && TrySampleOperatorDebug(leftRuntime);
        bool rightValid = enableRight && TrySampleOperatorDebug(rightRuntime);
        if (debugText == null || now < nextStatusTime) return;

        nextStatusTime = now + Mathf.Max(0.05f, fingerDebugRefreshInterval);
        string debugTitle = useControllerInput ? "CONTROLLER DEBUG" : "FINGER DEBUG";
        string status = "<size=16><color=yellow>" + debugTitle + "</color>  TR TB I M R P";
        if (enableLeft)
            status += leftValid
                ? FingerDebugRows("L", leftRuntime, false)
                : "\nL: WAITING FOR TRACKING";
        if (enableRight)
            status += rightValid
                ? FingerDebugRows("R", rightRuntime, false)
                : "\nR: WAITING FOR TRACKING";
        SetStatus(status + "</size>");
    }

    private bool TrySampleOperatorDebug(HandRuntime runtime)
    {
        if (useControllerInput)
        {
            if (!IsControllerTracked(runtime.isRight)) return false;
            SetControllerFingerCommands(runtime);
            return true;
        }
        if (!IsHandTrackingValid(runtime, true)) return false;
        return TryCalculateFingerAngles(runtime, runtime.rawFingers);
    }

    private void UpdateActivationGesture()
    {
        if (OVRManager.instance != null && !OVRManager.instance.isUserPresent)
        {
            ResetGesture();
            controllerGripHeld = false;
            leftRuntime.controllerGripHeld = false;
            rightRuntime.controllerGripHeld = false;
            leftRuntime.controllerControlActive = false;
            rightRuntime.controllerControlActive = false;
            if (useControllerInput && (captureActive || countingDown))
                StopCapture("<color=red>STOPPED - HEADSET REMOVED</color>");
            return;
        }
        if (!TeleopReady)
        {
            ResetGesture();
            activationRequiresRelease = true;
            controllerGripHeld = false;
            leftRuntime.controllerGripHeld = false;
            rightRuntime.controllerGripHeld = false;
            leftRuntime.controllerControlActive = false;
            rightRuntime.controllerControlActive = false;
            if (captureActive || countingDown)
                StopCapture("<color=orange>WAITING FOR ROBOT...</color>");
            if (!recordingDecisionPromptVisible)
                SetStatus("<color=orange>WAITING FOR ROBOT...</color>");
            return;
        }
        // A completed recording must be resolved before another teleoperation
        // session can be started.  Keep the decision prompt in control of the
        // status text and wait for the user's Save/Discard choice.
        if (recordingDecisionPromptVisible)
        {
            ResetGesture();
            return;
        }
        if (activationRequiresRelease)
        {
            if (!ActivationInputsReleased())
            {
                SetStatus("<color=orange>RELEASE GRIP/PINCH TO CONTINUE</color>");
                return;
            }
            activationRequiresRelease = false;
            ResetGesture();
            SetIdleStatus();
            return;
        }
        if (useControllerInput)
        {
            if (independentControllerGripStart)
                UpdateIndependentControllerGripHold();
            else
                UpdateControllerGripHold();
            return;
        }
        if (!AllEnabledHandsGestureValid())
        {
            ResetGesture();
            return;
        }

        bool pinching = (!enableLeft || leftHand.GetFingerIsPinching(OVRHand.HandFinger.Index)) &&
                         (!enableRight || rightHand.GetFingerIsPinching(OVRHand.HandFinger.Index));
        if (pinching)
        {
            gestureHoldTime += Time.unscaledDeltaTime;
            gestureCharged = gestureHoldTime >= holdTimeRequired &&
                             gestureHoldTime <= maxGestureDuration;
            if (!captureActive && !countingDown)
            {
                float progress = Mathf.Clamp01(gestureHoldTime / Mathf.Max(0.01f, holdTimeRequired));
                SetStatus(gestureCharged
                    ? "<color=green>RELEASE TO START</color>"
                    : "HOLDING " + Mathf.RoundToInt(progress * 100f) + "%");
            }
        }
        else
        {
            if (gestureCharged)
            {
                if (captureActive || countingDown) StopCapture("<color=red>STOPPED</color>");
                else StartCoroutine(StartCaptureSequence());
            }
            ResetGesture();
        }
    }

    private void UpdateControllerGripHold()
    {
        float leftGrip = enableLeft ? GetControllerGrip(false) : 0f;
        float rightGrip = enableRight ? GetControllerGrip(true) : 0f;
        bool anyEnabled = enableLeft || enableRight;
        bool allTracked = AllEnabledInputsReady();
        bool pressed = requireBothGripTriggers
            ? anyEnabled && (!enableLeft || leftGrip >= gripPressThreshold) &&
              (!enableRight || rightGrip >= gripPressThreshold)
            : (enableLeft && leftGrip >= gripPressThreshold) ||
              (enableRight && rightGrip >= gripPressThreshold);
        bool released = requireBothGripTriggers
            ? (enableLeft && leftGrip <= gripReleaseThreshold) ||
              (enableRight && rightGrip <= gripReleaseThreshold)
            : (!enableLeft || leftGrip <= gripReleaseThreshold) &&
               (!enableRight || rightGrip <= gripReleaseThreshold);

        if (!controllerGripHeld && pressed && allTracked)
        {
            controllerGripHeld = true;
            if (!captureActive && !countingDown)
                StartCoroutine(StartCaptureSequence());
        }
        else if (controllerGripHeld && released)
        {
            controllerGripHeld = false;
            if (captureActive || countingDown)
                StopCapture("<color=red>STOPPED - GRIP RELEASED</color>");
            else
                SetIdleStatus();
        }
    }

    private void UpdateIndependentControllerGripHold()
    {
        UpdateIndependentControllerGripSide(leftRuntime, false);
        UpdateIndependentControllerGripSide(rightRuntime, true);

        bool anyHeld = (enableLeft && leftRuntime.controllerGripHeld) ||
                       (enableRight && rightRuntime.controllerGripHeld);
        bool anyActive = (enableLeft && leftRuntime.controllerControlActive) ||
                         (enableRight && rightRuntime.controllerControlActive);
        if (!anyHeld && !anyActive && (captureActive || countingDown))
            StopCapture("<color=red>STOPPED - GRIP RELEASED</color>");
    }

    private void UpdateIndependentControllerGripSide(HandRuntime runtime, bool isRight)
    {
        bool enabledSide = isRight ? enableRight : enableLeft;
        if (!enabledSide)
        {
            runtime.controllerGripHeld = false;
            runtime.controllerControlActive = false;
            return;
        }

        float grip = GetControllerGrip(isRight);
        bool tracked = IsControllerTracked(isRight);
        if (!runtime.controllerGripHeld && grip >= gripPressThreshold && tracked)
        {
            runtime.controllerGripHeld = true;
            if (captureActive)
            {
                runtime.controllerControlActive = true;
                runtime.ResetTracking();
            }
            else if (!countingDown)
            {
                StartCoroutine(StartCaptureSequence());
            }
        }
        else if (runtime.controllerGripHeld && grip <= gripReleaseThreshold)
        {
            runtime.controllerGripHeld = false;
            runtime.controllerControlActive = false;
            runtime.ResetTracking();
        }
    }

    private bool AllEnabledHandsGestureValid()
    {
        if (!enableLeft && !enableRight) return false;
        return (!enableLeft || IsHandTrackingValid(leftRuntime, false)) &&
               (!enableRight || IsHandTrackingValid(rightRuntime, false));
    }

    private bool ActivationInputsReleased()
    {
        if (useControllerInput)
        {
            return (!enableLeft || GetControllerGrip(false) <= gripReleaseThreshold) &&
                   (!enableRight || GetControllerGrip(true) <= gripReleaseThreshold);
        }
        return (!enableLeft || leftHand == null ||
                !leftHand.GetFingerIsPinching(OVRHand.HandFinger.Index)) &&
               (!enableRight || rightHand == null ||
                !rightHand.GetFingerIsPinching(OVRHand.HandFinger.Index));
    }

    private void ResetGesture()
    {
        gestureCharged = false;
        gestureHoldTime = 0f;
    }

    private IEnumerator StartCaptureSequence()
    {
        if (recordingDecisionPromptVisible)
            yield break;

        countingDown = true;
        float remaining = preparationDelay;
        while (remaining > 0f)
        {
            remaining -= Time.unscaledDeltaTime;
            SetStatus("<color=orange>GET READY</color>\n" + Mathf.Max(0f, remaining).ToString("F1"));
            yield return null;
        }

        ResetAllTracking();
        if (useControllerInput)
        {
            if (enableLeft)
                leftRuntime.controllerHandButtonWasPressed =
                    GetControllerHandButton(false);
            if (enableRight)
                rightRuntime.controllerHandButtonWasPressed =
                    GetControllerHandButton(true);
        }
        hasReference = false;
        hasReferenceContinuity = false;
        yield return StartCoroutine(CalibrateReference());

        if (recordingDecisionPromptVisible ||
            !hasReference || !ValidateBodyReference() || !AllEnabledInputsReady())
        {
            countingDown = false;
            if (recordingDecisionPromptVisible)
                yield break;
            SetStatus("<color=red>CALIBRATION FAILED</color>");
            yield break;
        }

        captureActive = true;
        captureStartTime = Time.unscaledTimeAsDouble;
        completedCaptureDuration = 0.0;
        if (useControllerInput && independentControllerGripStart)
        {
            leftRuntime.controllerControlActive = enableLeft && leftRuntime.controllerGripHeld;
            rightRuntime.controllerControlActive = enableRight && rightRuntime.controllerGripHeld;
        }
        countingDown = false;
        nextSendTime = Time.unscaledTimeAsDouble;
        SetStatus("<color=green>CONTROL ACTIVE</color>");
    }

    private IEnumerator CalibrateReference()
    {
        int required = Mathf.Max(1, referenceCalibrationSamples);
        int count = 0;
        Vector3 positionSum = Vector3.zero;
        Vector4 rotationSum = Vector4.zero;
        Vector3 positionAnchor = Vector3.zero;
        Quaternion rotationAnchor = Quaternion.identity;
        double start = Time.unscaledTimeAsDouble;

        while (referenceCalibrationTimeout <= 0f ||
               Time.unscaledTimeAsDouble - start < referenceCalibrationTimeout)
        {
            if (!ValidateBodyReference())
            {
                count = 0;
                positionSum = Vector3.zero;
                rotationSum = Vector4.zero;
                yield return null;
                continue;
            }

            Vector3 position = chest.position;
            Quaternion rotation = chest.rotation;
            bool stable = count == 0 ||
                          ((referenceMaxPositionDeviation <= 0f ||
                            Vector3.Distance(positionAnchor, position) <= referenceMaxPositionDeviation) &&
                           (referenceMaxAngularDeviation <= 0f ||
                            Quaternion.Angle(rotationAnchor, rotation) <= referenceMaxAngularDeviation));
            if (!stable)
            {
                count = 0;
                positionSum = Vector3.zero;
                rotationSum = Vector4.zero;
            }
            if (count == 0)
            {
                positionAnchor = position;
                rotationAnchor = rotation;
            }
            if (Quaternion.Dot(rotationAnchor, rotation) < 0f)
                rotation = new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w);

            positionSum += position;
            rotationSum += new Vector4(rotation.x, rotation.y, rotation.z, rotation.w);
            count++;
            SetStatus("<color=yellow>CALIBRATING</color>\n" + count + "/" + required);

            if (count >= required)
            {
                referencePosition = positionSum / count;
                float magnitude = rotationSum.magnitude;
                if (magnitude <= Mathf.Epsilon) yield break;
                rotationSum /= magnitude;
                referenceRotation = new Quaternion(
                    rotationSum.x, rotationSum.y, rotationSum.z, rotationSum.w);
                hasReference = true;
                SetReferenceContinuity(position, chest.rotation);
                yield break;
            }
            yield return null;
        }
    }

    private bool AllEnabledInputsReady()
    {
        if (useControllerInput)
        {
            if (independentControllerGripStart)
                return (enableLeft && leftRuntime.controllerGripHeld && IsControllerTracked(false)) ||
                       (enableRight && rightRuntime.controllerGripHeld && IsControllerTracked(true));
            return (!enableLeft || IsControllerTracked(false)) &&
                   (!enableRight || IsControllerTracked(true));
        }
        return (!enableLeft || IsHandTrackingValid(leftRuntime, true)) &&
               (!enableRight || IsHandTrackingValid(rightRuntime, true));
    }

    private bool ValidateBodyReference()
    {
        if (bodySkeleton == null || !bodySkeleton.IsInitialized || !bodySkeleton.IsDataValid)
            return false;
        if (chest == null)
        {
            foreach (OVRBone bone in bodySkeleton.Bones)
            {
                if (bone.Id == OVRSkeleton.BoneId.Body_Chest)
                {
                    chest = bone.Transform;
                    break;
                }
            }
        }
        return IsFinitePose(chest);
    }

    private bool IsHandTrackingValid(HandRuntime runtime, bool requireBones)
    {
        if (runtime.hand == null || runtime.skeleton == null ||
            !runtime.hand.IsTracked || !runtime.skeleton.IsInitialized ||
            !runtime.skeleton.IsDataValid)
            return false;
        if (requireHighConfidence && runtime.hand.HandConfidence != OVRHand.TrackingConfidence.High)
            return false;
        if (!requireBones) return true;
        RefreshBoneCache(runtime);
        Transform wrist;
        return runtime.bones.TryGetValue(GetWristBoneId(runtime), out wrist) &&
               IsFinitePose(wrist);
    }

    private void RefreshBoneCache(HandRuntime runtime)
    {
        if (runtime.skeleton == null || runtime.skeleton.Bones == null) return;
        if (runtime.cachedBoneCount == runtime.skeleton.Bones.Count && runtime.bones.Count > 0)
            return;
        runtime.bones.Clear();
        foreach (OVRBone bone in runtime.skeleton.Bones)
            runtime.bones[bone.Id] = bone.Transform;
        runtime.cachedBoneCount = runtime.skeleton.Bones.Count;
    }

    private void AcquireOperatorInput(HandRuntime runtime, double now)
    {
        if (useControllerInput) AcquireController(runtime, now);
        else AcquireHand(runtime, now);
    }

    private void AcquireController(HandRuntime runtime, double now)
    {
        Transform controllerPose = GetControllerPose(runtime.isRight);
        if (!hasReference || !IsControllerTracked(runtime.isRight) ||
            !IsFinitePose(controllerPose))
        {
            runtime.ResetTracking(false);
            return;
        }

        Vector3 localOffset = runtime.isRight
            ? rightControllerPositionOffset
            : leftControllerPositionOffset;
        Vector3 rotationOffset = runtime.isRight
            ? rightControllerRotationOffsetEuler
            : leftControllerRotationOffsetEuler;
        Vector3 trackedPosition = controllerPose.position + controllerPose.rotation * localOffset;
        Quaternion trackedRotation = controllerPose.rotation * Quaternion.Euler(rotationOffset);

        if (!AcceptTrackingSample(runtime, trackedPosition, trackedRotation, now))
        {
            runtime.valid = false;
            return;
        }

        SetControllerFingerCommands(runtime);
        UpdateFilteredOutput(
            runtime, trackedPosition, trackedRotation, now,
            GetControllerMotionScale(runtime.isRight));
    }

    private void AcquireHand(HandRuntime runtime, double now)
    {
        if (!hasReference || !IsHandTrackingValid(runtime, true))
        {
            runtime.ResetTracking(false);
            return;
        }

        Transform wrist = runtime.bones[GetWristBoneId(runtime)];
        Vector3 localOffset = runtime.isRight
            ? rightWristPositionOffset
            : leftWristPositionOffset;
        Vector3 rotationOffset = runtime.isRight
            ? rightWristRotationOffsetEuler
            : leftWristRotationOffsetEuler;
        Vector3 trackedPosition = wrist.position + wrist.rotation * localOffset;
        Quaternion trackedRotation = wrist.rotation * Quaternion.Euler(rotationOffset);

        if (!AcceptTrackingSample(runtime, trackedPosition, trackedRotation, now))
        {
            runtime.valid = false;
            return;
        }

        if (!TryCalculateFingerAngles(runtime, runtime.rawFingers))
        {
            runtime.valid = false;
            return;
        }

        UpdateFilteredOutput(runtime, trackedPosition, trackedRotation, now, 1f);
    }

    private void UpdateFilteredOutput(
        HandRuntime runtime, Vector3 trackedPosition, Quaternion trackedRotation, double now,
        float motionScale)
    {
        Vector3 worldVector = trackedPosition - referencePosition;
        Vector3 localVector = Quaternion.Inverse(referenceRotation) * worldVector;
        Vector3 rawMappedPosition = new Vector3(-localVector.z, -localVector.x, localVector.y);
        Quaternion relative = Quaternion.Inverse(referenceRotation) * trackedRotation;
        Quaternion rawMappedRotation = new Quaternion(
            -relative.z, -relative.x, relative.y, relative.w);

        if (!runtime.relativePoseReady)
        {
            runtime.previousMappedPosition = rawMappedPosition;
            runtime.mappedPositionReady = true;
            runtime.previousMappedRotation = rawMappedRotation;
            runtime.mappedRotationReady = true;
            runtime.scaledPosition = Vector3.zero;
            runtime.scaledRotation = Quaternion.identity;
            runtime.relativePoseReady = true;
        }
        else if (!runtime.mappedPositionReady)
        {
            runtime.previousMappedPosition = rawMappedPosition;
            runtime.mappedPositionReady = true;
        }
        else
        {
            Vector3 movement = rawMappedPosition - runtime.previousMappedPosition;
            runtime.scaledPosition += movement * Mathf.Max(0f, motionScale);
            runtime.previousMappedPosition = rawMappedPosition;
        }

        if (!runtime.mappedRotationReady)
        {
            runtime.previousMappedRotation = rawMappedRotation;
            runtime.mappedRotationReady = true;
        }
        else
        {
            Quaternion rotationDelta = rawMappedRotation *
                                       Quaternion.Inverse(runtime.previousMappedRotation);
            Quaternion scaledDelta = Quaternion.SlerpUnclamped(
                Quaternion.identity, rotationDelta, Mathf.Max(0f, motionScale));
            runtime.scaledRotation = scaledDelta * runtime.scaledRotation;
            runtime.previousMappedRotation = rawMappedRotation;
        }

        Vector3 mappedPosition = runtime.scaledPosition;
        Quaternion mappedRotation = runtime.scaledRotation;

        float deltaTime = runtime.filterReady
            ? Mathf.Max(0f, (float)(now - runtime.filterTime))
            : 0f;
        if (!runtime.filterReady)
        {
            runtime.filteredPosition = mappedPosition;
            runtime.filteredRotation = mappedRotation;
            Array.Copy(runtime.rawFingers, runtime.filteredFingers, runtime.rawFingers.Length);
            runtime.filterReady = true;
        }
        else
        {
            runtime.filteredPosition = Vector3.Lerp(
                runtime.filteredPosition, mappedPosition, ResponseAlpha(positionResponse, deltaTime));
            runtime.filteredRotation = Quaternion.Slerp(
                runtime.filteredRotation, mappedRotation, ResponseAlpha(rotationResponse, deltaTime));
            float fingerAlpha = ResponseAlpha(fingerResponse, deltaTime);
            for (int i = 0; i < runtime.rawFingers.Length; i++)
                runtime.filteredFingers[i] = Mathf.Lerp(
                    runtime.filteredFingers[i], runtime.rawFingers[i], fingerAlpha);
        }
        runtime.filterTime = now;
        runtime.valid = true;
    }

    private void SetControllerFingerCommands(HandRuntime runtime)
    {
        bool pressed = GetControllerHandButton(runtime.isRight);
        if (pressed && !runtime.controllerHandButtonWasPressed)
            runtime.controllerHandClosed = !runtime.controllerHandClosed;
        runtime.controllerHandButtonWasPressed = pressed;

        float command = runtime.controllerHandClosed
            ? controllerHandClosedAngle
            : controllerHandOpenAngle;
        for (int i = 0; i < runtime.rawFingers.Length; i++)
        {
            runtime.humanFingerAngles[i] = command;
            runtime.rawFingers[i] = command;
        }
    }

    private float GetControllerMotionScale(bool isRight)
    {
        float trigger = GetControllerIndexTrigger(isRight);
        float denominator = indexTriggerClosedValue - indexTriggerOpenValue;
        float normalized = Mathf.Abs(denominator) <= Mathf.Epsilon
            ? 0f
            : Mathf.Clamp01((trigger - indexTriggerOpenValue) / denominator);
        float curved = movementScaleCurve == null
            ? normalized
            : Mathf.Clamp01(movementScaleCurve.Evaluate(normalized));
        return Mathf.Lerp(
            movementScaleTriggerReleased, movementScaleTriggerPressed, curved);
    }

    private bool GetControllerHandButton(bool isRight)
    {
        OVRInput.Controller controller = isRight
            ? OVRInput.Controller.RTouch
            : OVRInput.Controller.LTouch;
        ControllerFaceButton selection = isRight ? rightHandButton : leftHandButton;
        bool primary = OVRInput.Get(OVRInput.Button.One, controller);
        bool secondary = OVRInput.Get(OVRInput.Button.Two, controller);
        if (selection == ControllerFaceButton.Primary) return primary;
        if (selection == ControllerFaceButton.Secondary) return secondary;
        return primary || secondary;
    }

    private Transform GetControllerPose(bool isRight)
    {
        Transform poseOverride = isRight
            ? rightControllerPoseOverride
            : leftControllerPoseOverride;
        if (poseOverride != null) return poseOverride;
        if (cameraRig == null) return null;
        return isRight ? cameraRig.rightControllerAnchor : cameraRig.leftControllerAnchor;
    }

    private bool IsControllerTracked(bool isRight)
    {
        OVRInput.Controller controller = isRight
            ? OVRInput.Controller.RTouch
            : OVRInput.Controller.LTouch;
        return OVRInput.GetControllerPositionTracked(controller) &&
               OVRInput.GetControllerOrientationTracked(controller) &&
               IsFinitePose(GetControllerPose(isRight));
    }

    private static float GetControllerIndexTrigger(bool isRight)
    {
        OVRInput.Controller controller = isRight
            ? OVRInput.Controller.RTouch
            : OVRInput.Controller.LTouch;
        return OVRInput.Get(OVRInput.Axis1D.PrimaryIndexTrigger, controller);
    }

    private static float GetControllerGrip(bool isRight)
    {
        OVRInput.Controller controller = isRight
            ? OVRInput.Controller.RTouch
            : OVRInput.Controller.LTouch;
        return OVRInput.Get(OVRInput.Axis1D.PrimaryHandTrigger, controller);
    }

    private bool AcceptTrackingSample(
        HandRuntime runtime, Vector3 position, Quaternion rotation, double now)
    {
        int required = Mathf.Max(1, stableSamplesRequired);
        if (!runtime.hasPrevious)
        {
            SetPreviousHandSample(runtime, position, rotation, now);
            runtime.stableCount = 1;
            if (required == 1)
            {
                runtime.trackingReady = true;
                return true;
            }
            return false;
        }

        float deltaTime = (float)(now - runtime.previousTime);
        bool plausible = deltaTime > Mathf.Epsilon &&
                         (maxTrackingSampleGap <= 0f || deltaTime <= maxTrackingSampleGap);
        if (plausible && maxTrackingSpeed > 0f)
            plausible = Vector3.Distance(position, runtime.previousPosition) / deltaTime <= maxTrackingSpeed;
        if (plausible && maxTrackingAngularSpeed > 0f)
            plausible = Quaternion.Angle(rotation, runtime.previousRotation) / deltaTime <=
                        maxTrackingAngularSpeed;

        SetPreviousHandSample(runtime, position, rotation, now);
        if (!plausible)
        {
            runtime.trackingReady = false;
            runtime.stableCount = 1;
            runtime.filterReady = false;
            return false;
        }
        if (!runtime.trackingReady)
        {
            runtime.stableCount++;
            if (runtime.stableCount < required) return false;
            runtime.trackingReady = true;
            runtime.filterReady = false;
        }
        return true;
    }

    private static void SetPreviousHandSample(
        HandRuntime runtime, Vector3 position, Quaternion rotation, double now)
    {
        runtime.previousPosition = position;
        runtime.previousRotation = rotation;
        runtime.previousTime = now;
        runtime.hasPrevious = true;
    }

    private bool TryCalculateFingerAngles(HandRuntime runtime, float[] output)
    {
        float thumbBend;
        float indexBend;
        float middleBend;
        float ringBend;
        float pinkyBend;
        float thumbRotation;
        bool isOpenXr = IsOpenXrHand(runtime);
        if (!TryBendSum(runtime, isOpenXr ? XrThumbBendChain : OvrThumbBendChain, out thumbBend) ||
            !TryBendSum(runtime, isOpenXr ? XrIndexBendChain : OvrIndexBendChain, out indexBend) ||
            !TryBendSum(runtime, isOpenXr ? XrMiddleBendChain : OvrMiddleBendChain, out middleBend) ||
            !TryBendSum(runtime, isOpenXr ? XrRingBendChain : OvrRingBendChain, out ringBend) ||
            !TryBendSum(runtime, isOpenXr ? XrPinkyBendChain : OvrPinkyBendChain, out pinkyBend) ||
            !TryThumbRotation(runtime, out thumbRotation))
            return false;

        runtime.humanFingerAngles[0] = thumbRotation;
        runtime.humanFingerAngles[1] = thumbBend;
        runtime.humanFingerAngles[2] = indexBend;
        runtime.humanFingerAngles[3] = middleBend;
        runtime.humanFingerAngles[4] = ringBend;
        runtime.humanFingerAngles[5] = pinkyBend;

        output[0] = MapToRobotAngle(
            thumbRotation, thumbRotationOpenAngle, thumbRotationClosedAngle);
        output[1] = MapToRobotAngle(thumbBend, thumbBendOpenAngle, thumbBendClosedAngle);
        output[2] = MapToRobotAngle(indexBend, indexOpenAngle, indexClosedAngle);
        output[3] = MapToRobotAngle(middleBend, middleOpenAngle, middleClosedAngle);
        output[4] = MapToRobotAngle(ringBend, ringOpenAngle, ringClosedAngle);
        output[5] = MapToRobotAngle(pinkyBend, pinkyOpenAngle, pinkyClosedAngle);
        return true;
    }

    private static bool TryBendSum(
        HandRuntime runtime, OVRSkeleton.BoneId[] chain, out float bend)
    {
        bend = 0f;
        for (int i = 0; i < chain.Length; i++)
        {
            Transform bone;
            if (!runtime.bones.TryGetValue(chain[i], out bone) || bone == null)
                return false;
        }
        for (int i = 1; i < chain.Length - 1; i++)
        {
            Vector3 incoming = runtime.bones[chain[i]].position -
                               runtime.bones[chain[i - 1]].position;
            Vector3 outgoing = runtime.bones[chain[i + 1]].position -
                               runtime.bones[chain[i]].position;
            if (incoming.sqrMagnitude <= 1e-10f || outgoing.sqrMagnitude <= 1e-10f)
                return false;
            bend += Vector3.Angle(incoming, outgoing);
        }
        return IsFinite(bend);
    }

    private static bool TryThumbRotation(HandRuntime runtime, out float angle)
    {
        angle = 0f;
        Transform wrist;
        Transform indexBase;
        Transform thumb0;
        Transform thumb2;
        bool isOpenXr = IsOpenXrHand(runtime);
        OVRSkeleton.BoneId wristId = GetWristBoneId(runtime);
        OVRSkeleton.BoneId indexBaseId = isOpenXr
            ? OVRSkeleton.BoneId.XRHand_IndexProximal
            : OVRSkeleton.BoneId.Hand_Index1;
        OVRSkeleton.BoneId thumb0Id = isOpenXr
            ? OVRSkeleton.BoneId.XRHand_ThumbMetacarpal
            : OVRSkeleton.BoneId.Hand_Thumb0;
        OVRSkeleton.BoneId thumb2Id = isOpenXr
            ? OVRSkeleton.BoneId.XRHand_ThumbProximal
            : OVRSkeleton.BoneId.Hand_Thumb2;
        if (!runtime.bones.TryGetValue(wristId, out wrist) ||
            !runtime.bones.TryGetValue(indexBaseId, out indexBase) ||
            !runtime.bones.TryGetValue(thumb0Id, out thumb0) ||
            !runtime.bones.TryGetValue(thumb2Id, out thumb2))
            return false;
        Vector3 indexDirection = indexBase.position - wrist.position;
        Vector3 thumbDirection = thumb2.position - thumb0.position;
        if (indexDirection.sqrMagnitude <= 1e-10f || thumbDirection.sqrMagnitude <= 1e-10f)
            return false;
        angle = Vector3.Angle(indexDirection, thumbDirection);
        return IsFinite(angle);
    }

    private static bool IsOpenXrHand(HandRuntime runtime)
    {
        OVRSkeleton.SkeletonType type = runtime.skeleton.GetSkeletonType();
        return type == OVRSkeleton.SkeletonType.XRHandLeft ||
               type == OVRSkeleton.SkeletonType.XRHandRight;
    }

    private static OVRSkeleton.BoneId GetWristBoneId(HandRuntime runtime)
    {
        return IsOpenXrHand(runtime)
            ? OVRSkeleton.BoneId.XRHand_Wrist
            : OVRSkeleton.BoneId.Hand_WristRoot;
    }

    private float MapToRobotAngle(float value, float openValue, float closedValue)
    {
        float denominator = closedValue - openValue;
        float normalized = Mathf.Abs(denominator) <= Mathf.Epsilon
            ? 0f
            : Mathf.Clamp01((value - openValue) / denominator);
        return Mathf.Lerp(robotOpenAngle, robotClosedAngle, normalized);
    }

    private static float ResponseAlpha(float response, float deltaTime)
    {
        if (response <= 0f || deltaTime <= 0f) return 1f;
        return 1f - Mathf.Exp(-response * deltaTime);
    }

    private void Publish(double now)
    {
        if (enableLeft && leftRuntime.valid &&
            (!useControllerInput || leftRuntime.controllerControlActive))
        {
            SendPose(leftPoseStream, leftRuntime, leftPoseBuffer);
            SendFingers(leftFingerStream, leftRuntime, leftFingerBuffer);
        }
        if (enableRight && rightRuntime.valid &&
            (!useControllerInput || rightRuntime.controllerControlActive))
        {
            SendPose(rightPoseStream, rightRuntime, rightPoseBuffer);
            SendFingers(rightFingerStream, rightRuntime, rightFingerBuffer);
        }

        if (debugText != null && now >= nextStatusTime)
        {
            nextStatusTime = now + (showFingerDebug
                ? Mathf.Max(0.05f, fingerDebugRefreshInterval)
                : 0.25f);
            string left = enableLeft && (!useControllerInput || leftRuntime.controllerControlActive)
                ? StreamStatus(leftRuntime, leftPoseStream, leftFingerStream) : "OFF";
            string right = enableRight && (!useControllerInput || rightRuntime.controllerControlActive)
                ? StreamStatus(rightRuntime, rightPoseStream, rightFingerStream) : "OFF";
            string status = "<color=green>CONTROL ACTIVE</color>\nDuration: " +
                            FormatDuration(now - captureStartTime) +
                            "\nL: " + left + "\nR: " + right;
            if (showFingerDebug)
            {
                status += "\n<size=16>TR TB I M R P  (degrees)";
                if (enableLeft && leftRuntime.valid &&
                    (!useControllerInput || leftRuntime.controllerControlActive))
                    status += FingerDebugRows("L", leftRuntime, true);
                if (enableRight && rightRuntime.valid &&
                    (!useControllerInput || rightRuntime.controllerControlActive))
                    status += FingerDebugRows("R", rightRuntime, true);
                status += "</size>";
            }
            SetStatus(status);
        }
    }

    private static string FingerDebugRows(
        string side, HandRuntime runtime, bool useFilteredCommands)
    {
        float[] commands = useFilteredCommands
            ? runtime.filteredFingers
            : runtime.rawFingers;
        return "\n" + side + " raw " + FormatFingerValues(runtime.humanFingerAngles) +
               "\n" + side + " cmd " + FormatFingerValues(commands);
    }

    private static string FormatFingerValues(float[] values)
    {
        return values[0].ToString("F0") + " " +
               values[1].ToString("F0") + " " +
               values[2].ToString("F0") + " " +
               values[3].ToString("F0") + " " +
               values[4].ToString("F0") + " " +
               values[5].ToString("F0");
    }

    private static string StreamStatus(HandRuntime runtime, UdpStream pose, UdpStream fingers)
    {
        if (!runtime.valid) return "TRACKING LOST";
        if (pose.client == null || fingers.client == null) return "WAITING FOR CLIENT";
        return "SENDING (" + Math.Min(pose.packetsSent, fingers.packetsSent) + ")";
    }

    private static void SendPose(UdpStream stream, HandRuntime runtime, byte[] buffer)
    {
        runtime.poseValues[0] = runtime.filteredPosition.x;
        runtime.poseValues[1] = runtime.filteredPosition.y;
        runtime.poseValues[2] = runtime.filteredPosition.z;
        runtime.poseValues[3] = runtime.filteredRotation.x;
        runtime.poseValues[4] = runtime.filteredRotation.y;
        runtime.poseValues[5] = runtime.filteredRotation.z;
        runtime.poseValues[6] = runtime.filteredRotation.w;
        Buffer.BlockCopy(runtime.poseValues, 0, buffer, 0, PosePacketSize);
        Send(stream, buffer);
    }

    private static void SendFingers(UdpStream stream, HandRuntime runtime, byte[] buffer)
    {
        Buffer.BlockCopy(runtime.filteredFingers, 0, buffer, 8, 6 * sizeof(float));
        Send(stream, buffer);
    }

    private static void Send(UdpStream stream, byte[] buffer)
    {
        if (stream == null || stream.socket == null || stream.client == null) return;
        try
        {
            stream.socket.Send(buffer, buffer.Length, stream.client);
            stream.packetsSent++;
        }
        catch (SocketException) { }
        catch (ObjectDisposedException) { }
    }

    private static void InitializeFingerHeader(byte[] buffer, bool isRight)
    {
        buffer[0] = (byte)'Q';
        buffer[1] = (byte)'H';
        buffer[2] = (byte)'N';
        buffer[3] = (byte)'D';
        buffer[4] = FingerProtocolVersion;
        buffer[5] = isRight ? (byte)1 : (byte)0;
        buffer[6] = 0;
        buffer[7] = 0;
    }

    private void PollHandshake(UdpStream stream)
    {
        if (stream == null || stream.socket == null) return;
        while (stream.socket.Available > 0)
        {
            try
            {
                IPEndPoint source = new IPEndPoint(IPAddress.Any, 0);
                byte[] data = stream.socket.Receive(ref source);
                string message = Encoding.UTF8.GetString(data).Trim();
                if (message == "CONNECT")
                    stream.client = source;
                else if (stream == leftPoseStream || stream == rightPoseStream)
                    ApplyTeleopReadiness(stream, message);
            }
            catch (SocketException) { break; }
            catch (ObjectDisposedException) { break; }
        }
    }

    private bool TeleopReady
    {
        get
        {
            bool anyEnabled = enableLeft || enableRight;
            return anyEnabled &&
                   (!enableLeft || leftTeleopReady) &&
                   (!enableRight || rightTeleopReady);
        }
    }

    private void ApplyTeleopReadiness(UdpStream stream, string message)
    {
        bool? ready = null;
        if (message == "TELEOP_WAIT") ready = false;
        else if (message == "TELEOP_READY") ready = true;
        if (!ready.HasValue) return;

        if (stream == leftPoseStream)
            leftTeleopReady = ready.Value;
        else if (stream == rightPoseStream)
            rightTeleopReady = ready.Value;
        if (!ready.Value)
            activationRequiresRelease = true;

        if (!captureActive && !countingDown && !recordingDecisionPromptVisible)
            SetIdleStatus();
    }

    private void PollRecordingDecisionResponses()
    {
        if (recordDecisionStream == null || recordDecisionStream.socket == null) return;
        while (recordDecisionStream.socket.Available > 0)
        {
            try
            {
                IPEndPoint source = new IPEndPoint(IPAddress.Any, 0);
                byte[] data = recordDecisionStream.socket.Receive(ref source);
                // ACKs identify Python's actual endpoint; use it for retries.
                recordDecisionStream.client = source;
                string message = Encoding.UTF8.GetString(data).Trim();
                if (message == "CONNECT")
                {
                    recordDecisionStream.client = source;
                }
                else if (message.StartsWith("ACK:", StringComparison.Ordinal))
                {
                    string acknowledged = message.Substring(4);
                    if (recordingDecisionMessage == acknowledged)
                    {
                        recordingDecisionMessage = null;
                    }
                }
            }
            catch (SocketException) { break; }
            catch (ObjectDisposedException) { break; }
        }
    }

    private void SendRecordingDecisionMessage(double now)
    {
        if (String.IsNullOrEmpty(recordingDecisionMessage) ||
            recordDecisionStream == null || recordDecisionStream.client == null ||
            now < nextRecordingDecisionSendTime)
            return;
        try
        {
            byte[] payload = Encoding.UTF8.GetBytes(recordingDecisionMessage);
            recordDecisionStream.socket.Send(
                payload, payload.Length, recordDecisionStream.client);
            nextRecordingDecisionSendTime = now + 0.25;
        }
        catch (SocketException) { }
        catch (ObjectDisposedException) { }
    }

    private void UpdateRecordingDecisionTriggerInput()
    {
        if (!recordingDecisionPromptVisible)
            return;

        bool savePressed = GetRecordingDecisionTriggerPressed(false);
        bool discardPressed = GetRecordingDecisionTriggerPressed(true);
        if (savePressed && !recordingSaveTriggerWasPressed)
            SubmitRecordingDecision("SAVE");
        else if (discardPressed && !recordingDiscardTriggerWasPressed)
            SubmitRecordingDecision("DISCARD");
        recordingSaveTriggerWasPressed = savePressed;
        recordingDiscardTriggerWasPressed = discardPressed;
    }

    private bool GetRecordingDecisionTriggerPressed(bool isRight)
    {
        return GetControllerIndexTrigger(isRight) >= recordingDecisionTriggerThreshold;
    }

    private void SetupRecordingDecisionUi()
    {
        if (saveRecordingButton == null || discardRecordingButton == null)
            CreateRecordingDecisionUi();
        if (saveRecordingButton == null || discardRecordingButton == null)
        {
            Debug.LogError("QuestBareHandTeleop could not create recording decision buttons.");
            return;
        }
        saveRecordingButton.onClick.AddListener(() => SubmitRecordingDecision("SAVE"));
        discardRecordingButton.onClick.AddListener(() => SubmitRecordingDecision("DISCARD"));
        SetRecordingDecisionUiVisible(false);
    }

    private void CreateRecordingDecisionUi()
    {
        Transform parent = cameraRig != null && cameraRig.centerEyeAnchor != null
            ? cameraRig.centerEyeAnchor
            : (Camera.main != null ? Camera.main.transform : transform);
        generatedRecordingDecisionUi = new GameObject("RecordingDecisionCanvas");
        generatedRecordingDecisionUi.transform.SetParent(parent, false);
        generatedRecordingDecisionUi.transform.localPosition = new Vector3(0f, 0f, 1.5f);
        generatedRecordingDecisionUi.transform.localRotation = Quaternion.identity;
        generatedRecordingDecisionUi.transform.localScale = Vector3.one * 0.0015f;

        recordingDecisionCanvas = generatedRecordingDecisionUi.AddComponent<Canvas>();
        recordingDecisionCanvas.renderMode = RenderMode.WorldSpace;
        recordingDecisionCanvas.worldCamera = Camera.main;
        RectTransform canvasRect = recordingDecisionCanvas.GetComponent<RectTransform>();
        canvasRect.sizeDelta = new Vector2(900f, 500f);
        CanvasScaler scaler = generatedRecordingDecisionUi.AddComponent<CanvasScaler>();
        scaler.dynamicPixelsPerUnit = 10f;
        if (AddOptionalComponent(
                generatedRecordingDecisionUi,
                "UnityEngine.EventSystems.OVRRaycaster",
                "OVRRaycaster") == null)
            generatedRecordingDecisionUi.AddComponent<GraphicRaycaster>();
        EnsureRecordingDecisionEventSystem();

        GameObject panel = new GameObject("Panel");
        panel.transform.SetParent(generatedRecordingDecisionUi.transform, false);
        Image panelImage = panel.AddComponent<Image>();
        panelImage.color = new Color(0.03f, 0.04f, 0.07f, 0.96f);
        SetUiRect(panel.GetComponent<RectTransform>(), 0f, 0f, 900f, 500f);

        CreateUiText(panel.transform, "Teleoperation recording", 0f, 145f, 820f, 70f, 34);
        CreateUiText(
            panel.transform,
            "Save this recording or discard it?",
            0f,
            65f,
            820f,
            80f,
            28);
        recordingDecisionDurationText = CreateUiText(
            panel.transform, "", 0f, -15f, 820f, 55f, 26);
        saveRecordingButton = CreateUiButton(panel.transform, "SAVE", -210f, -145f);
        discardRecordingButton = CreateUiButton(panel.transform, "DISCARD", 210f, -145f);
    }

    private static Text CreateUiText(
        Transform parent, string content, float x, float y,
        float width, float height, int fontSize)
    {
        GameObject textObject = new GameObject("Text");
        textObject.transform.SetParent(parent, false);
        Text text = textObject.AddComponent<Text>();
        text.text = content;
        text.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
        text.fontSize = fontSize;
        text.alignment = TextAnchor.MiddleCenter;
        text.color = Color.white;
        SetUiRect(textObject.GetComponent<RectTransform>(), x, y, width, height);
        return text;
    }

    private static Button CreateUiButton(Transform parent, string label, float x, float y)
    {
        GameObject buttonObject = new GameObject(label + "Button");
        buttonObject.transform.SetParent(parent, false);
        Image image = buttonObject.AddComponent<Image>();
        image.color = new Color(0.12f, 0.42f, 0.78f, 1f);
        Button button = buttonObject.AddComponent<Button>();
        ColorBlock colors = button.colors;
        colors.highlightedColor = new Color(0.22f, 0.58f, 0.95f, 1f);
        colors.pressedColor = new Color(0.08f, 0.25f, 0.5f, 1f);
        button.colors = colors;
        CreateUiText(buttonObject.transform, label, 0f, 0f, 300f, 100f, 30);
        SetUiRect(buttonObject.GetComponent<RectTransform>(), x, y, 300f, 100f);
        return button;
    }

    private static void SetUiRect(RectTransform rect, float x, float y, float width, float height)
    {
        rect.anchorMin = new Vector2(0.5f, 0.5f);
        rect.anchorMax = new Vector2(0.5f, 0.5f);
        rect.pivot = new Vector2(0.5f, 0.5f);
        rect.anchoredPosition = new Vector2(x, y);
        rect.sizeDelta = new Vector2(width, height);
    }

    private static void EnsureRecordingDecisionEventSystem()
    {
        EventSystem eventSystem = EventSystem.current;
        if (eventSystem == null)
        {
            GameObject eventSystemObject = new GameObject("RecordingDecisionEventSystem");
            eventSystem = eventSystemObject.AddComponent<EventSystem>();
        }
        if (eventSystem.gameObject.GetComponent("OVRInputModule") == null &&
            eventSystem.gameObject.GetComponent<StandaloneInputModule>() == null)
        {
            if (AddOptionalComponent(
                    eventSystem.gameObject,
                    "UnityEngine.EventSystems.OVRInputModule",
                    "OVRInputModule") == null)
                eventSystem.gameObject.AddComponent<StandaloneInputModule>();
        }
    }

    private static Component AddOptionalComponent(GameObject target, params string[] typeNames)
    {
        foreach (System.Reflection.Assembly assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            foreach (string typeName in typeNames)
            {
                Type componentType = assembly.GetType(typeName, false);
                if (componentType != null && typeof(Component).IsAssignableFrom(componentType))
                    return target.AddComponent(componentType);
            }
        }
        return null;
    }

    private void SetRecordingDecisionUiVisible(bool visible)
    {
        if (saveRecordingButton != null)
            saveRecordingButton.gameObject.SetActive(visible);
        if (discardRecordingButton != null)
            discardRecordingButton.gameObject.SetActive(visible);
        if (recordingDecisionCanvas != null)
            recordingDecisionCanvas.enabled = visible;
    }

    private void BeginRecordingDecisionPrompt()
    {
        recordingDecisionSequence++;
        activeRecordingDecisionSequence = recordingDecisionSequence;
        recordingDecisionPromptVisible = true;
        recordingDecisionMessage = "END:" + activeRecordingDecisionSequence;
        nextRecordingDecisionSendTime = 0.0;
        recordingSaveTriggerWasPressed = GetRecordingDecisionTriggerPressed(false);
        recordingDiscardTriggerWasPressed = GetRecordingDecisionTriggerPressed(true);
        string duration = FormatDuration(completedCaptureDuration);
        if (recordingDecisionDurationText != null)
            recordingDecisionDurationText.text = "Session duration: " + duration;
        SetRecordingDecisionUiVisible(true);
        SetStatus("RECORDING COMPLETE\nDuration: " + duration +
                  "\nLeft index trigger: SAVE    Right index trigger: DISCARD");
    }

    private void SubmitRecordingDecision(string decision)
    {
        recordingDecisionPromptVisible = false;
        recordingDecisionMessage = decision + ":" + activeRecordingDecisionSequence;
        nextRecordingDecisionSendTime = 0.0;
        Debug.Log("QuestBareHandTeleop recording decision: " + recordingDecisionMessage);
        // Treat the next grip/pinch as a fresh activation gesture.  This also
        // lets a grip that remained held while the prompt was visible start
        // only after the decision has been submitted.
        ResetGesture();
        controllerGripHeld = false;
        activationRequiresRelease = true;
        leftRuntime.controllerGripHeld = false;
        rightRuntime.controllerGripHeld = false;
        leftRuntime.controllerControlActive = false;
        rightRuntime.controllerControlActive = false;
        SetRecordingDecisionUiVisible(false);
        SetIdleStatus();
    }

    private bool HasTrackingOriginJump()
    {
        if (!IsFinitePose(chest)) return false;
        if (!hasReferenceContinuity)
        {
            SetReferenceContinuity(chest.position, chest.rotation);
            return false;
        }
        bool positionJump = trackingOriginJumpDistance > 0f &&
                            Vector3.Distance(previousReferencePosition, chest.position) >
                            trackingOriginJumpDistance;
        bool rotationJump = trackingOriginJumpAngle > 0f &&
                            Quaternion.Angle(previousReferenceRotation, chest.rotation) >
                            trackingOriginJumpAngle;
        SetReferenceContinuity(chest.position, chest.rotation);
        return positionJump || rotationJump;
    }

    private void SetReferenceContinuity(Vector3 position, Quaternion rotation)
    {
        previousReferencePosition = position;
        previousReferenceRotation = rotation;
        hasReferenceContinuity = true;
    }

    private void StopCapture(string message)
    {
        bool wasCaptureActive = captureActive;
        if (wasCaptureActive)
            completedCaptureDuration = Math.Max(
                0.0, Time.unscaledTimeAsDouble - captureStartTime);
        StopAllCoroutines();
        captureActive = false;
        captureStartTime = 0.0;
        countingDown = false;
        controllerGripHeld = false;
        leftRuntime.controllerGripHeld = false;
        rightRuntime.controllerGripHeld = false;
        leftRuntime.controllerControlActive = false;
        rightRuntime.controllerControlActive = false;
        hasReference = false;
        hasReferenceContinuity = false;
        ResetAllTracking();
        SetStatus(message);
        if (wasCaptureActive)
            BeginRecordingDecisionPrompt();
    }

    private static string FormatDuration(double seconds)
    {
        int totalSeconds = Math.Max(0, (int)Math.Floor(seconds));
        int hours = totalSeconds / 3600;
        int minutes = (totalSeconds % 3600) / 60;
        int remainingSeconds = totalSeconds % 60;
        return string.Format("{0:00}:{1:00}:{2:00}", hours, minutes, remainingSeconds);
    }

    private void ResetAllTracking(bool resetRelativePose = true)
    {
        leftRuntime.ResetTracking(resetRelativePose);
        rightRuntime.ResetTracking(resetRelativePose);
    }

    private static bool IsFinitePose(Transform value)
    {
        if (value == null) return false;
        Quaternion rotation = value.rotation;
        Vector3 position = value.position;
        return IsFinite(position.x) && IsFinite(position.y) && IsFinite(position.z) &&
               IsFinite(rotation.x) && IsFinite(rotation.y) && IsFinite(rotation.z) &&
               IsFinite(rotation.w) &&
               rotation.x * rotation.x + rotation.y * rotation.y +
               rotation.z * rotation.z + rotation.w * rotation.w > Mathf.Epsilon;
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    private void SetStatus(string message)
    {
        if (debugText != null) debugText.text = message;
    }

    private void SetIdleStatus()
    {
        SetStatus(TeleopReady
            ? (useControllerInput
                ? "READY - hold grip to teleoperate"
                : "READY - pinch, hold, and release")
            : "<color=orange>WAITING FOR ROBOT...</color>");
    }

    private void OnDestroy()
    {
        CloseStream(leftPoseStream);
        CloseStream(rightPoseStream);
        CloseStream(leftFingerStream);
        CloseStream(rightFingerStream);
        CloseStream(recordDecisionStream);
    }

    private static void CloseStream(UdpStream stream)
    {
        if (stream == null || stream.socket == null) return;
        stream.socket.Close();
        stream.socket = null;
    }
}
