using System.Collections;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.Serialization;

public class DexmoBodyTrackingServer : MonoBehaviour
{
    private const double SendTimeTolerance = 1e-6;
    private const double UdpStatusRefreshInterval = 0.25;
    private const double UdpSendingIndicatorDuration = 0.5;

    [Header("Component Setup")]
    public OVRSkeleton bodySkeleton;
    public Transform dexmoLeftWrist;
    public Transform dexmoRightWrist;

    [Header("Network Settings")]
    public int leftHandPort = 5005;
    public int rightHandPort = 5006;
    public int targetSampleRate = 72;

    [Header("Debug")]
    [Tooltip("If true, constructs a string and shows it on the UI. Disable this for maximum performance.")]
    public bool showDebugPayload = false;
    [Tooltip("Shows whether each UDP stream is actively sending and its packet count.")]
    public bool showUdpSendStatus = true;
    public TextMeshProUGUI debugText;

    [Header("Dexmo Gesture Settings")]
    public Transform dexmoLeftThumbTip;
    public Transform dexmoLeftIndexTip;
    public Transform dexmoRightThumbTip;
    public Transform dexmoRightIndexTip;
    public float pinchThreshold = 0.01f;

    [Tooltip("How long to hold to charge the action.")]
    public float holdTimeRequired = 1.5f;

    [Tooltip("If held longer than this, the action cancels/resets.")]
    public float maxGestureDuration = 4.0f; // New variable

    private float currentHoldTime = 0f;
    private bool isGestureCharged = false;
    public float preparationDelay = 2.0f;

    [Header("Filter Tuning")]
    [FormerlySerializedAs("minCutoff")]
    public float positionMinCutoff = 0.5f;
    [FormerlySerializedAs("beta")]
    public float positionBeta = 0.5f;
    public float rotationMinCutoff = 0.5f;
    public float rotationBeta = 0.5f;
    public float rotationDerivativeCutoff = 1.0f;

    [Header("Reference Calibration")]
    [Min(1)]
    public int referenceCalibrationSamples = 10;
    [Tooltip("Maximum position spread among chest samples used for calibration. Set to 0 to disable.")]
    public float referenceMaxPositionDeviation = 0.05f;
    [Tooltip("Maximum angular spread among chest samples used for calibration. Set to 0 to disable.")]
    public float referenceMaxAngularDeviation = 10.0f;
    [Tooltip("Maximum time allowed for stable reference calibration. Set to 0 to disable the timeout.")]
    public float referenceCalibrationTimeout = 5.0f;

    [Header("Tracking Origin Detection")]
    [Tooltip("A larger chest displacement between valid samples invalidates the frozen reference. Set to 0 to disable.")]
    public float trackingOriginJumpDistance = 0.15f;
    [Tooltip("A larger chest rotation between valid samples invalidates the frozen reference. Set to 0 to disable.")]
    public float trackingOriginJumpAngle = 15.0f;

    [Header("Tracking Validation")]
    [Min(1)]
    public int stableSamplesRequired = 8;
    [Tooltip("Samples faster than this are treated as tracking jumps. Set to 0 to disable.")]
    public float maxTrackingSpeed = 3.0f;
    [Tooltip("Angular samples faster than this are treated as tracking jumps. Set to 0 to disable.")]
    public float maxTrackingAngularSpeed = 1080.0f;
    [Tooltip("A longer gap restarts tracking recovery. Set to 0 to disable.")]
    public float maxTrackingSampleGap = 0.1f;

    // --- Internal State ---
    private bool isPositionActive = false;
    private bool isCountingDown = false;
    private Transform cachedChest;

    // Captured once when teleoperation starts and kept fixed until capture restarts.
    private Vector3 frozenReferencePosition;
    private Quaternion frozenReferenceRotation;
    private bool hasFrozenReference;
    private bool hasReferenceContinuitySample;
    private bool referenceInvalidatedByOrigin;
    private Vector3 previousReferencePosition;
    private Quaternion previousReferenceRotation;

    // --- Network & Buffers ---
    private UdpClient udpLeft, udpRight;
    private IPEndPoint clientLeftEP, clientRightEP;
    private IPEndPoint tempEP;
    private bool isLeftConnected, isRightConnected;
    private double nextSendTime;
    private double sendInterval;
    private double nextUdpStatusUpdateTime;
    private double lastLeftPacketSentTime = -1.0;
    private double lastRightPacketSentTime = -1.0;
    private ulong leftPacketsSent;
    private ulong rightPacketsSent;

    // Buffer for Binary Data: 7 floats * 4 bytes = 28 bytes
    // Layout: [PosX, PosY, PosZ, RotX, RotY, RotZ, RotW]
    private byte[] sendBuffer = new byte[28];

    // Buffer for Debug String (reused to avoid GC)
    private StringBuilder debugSB = new StringBuilder(128);

    // --- Filters ---
    private DexmoOneEuroFilter filterPosLeft, filterPosRight;
    private DexmoOneEuroFilterQuaternion filterRotLeft, filterRotRight;

    private sealed class HandTrackingState
    {
        public bool hasPreviousSample;
        public bool isReady;
        public int stableSampleCount;
        public double previousTimestamp;
        public Vector3 previousPosition;
        public Quaternion previousRotation;

        public void Reset()
        {
            hasPreviousSample = false;
            isReady = false;
            stableSampleCount = 0;
        }
    }

    private readonly HandTrackingState trackingLeft = new HandTrackingState();
    private readonly HandTrackingState trackingRight = new HandTrackingState();

    private sealed class FilteredHandPose
    {
        public bool isValid;
        public Vector3 position;
        public Quaternion rotation;
    }

    private readonly FilteredHandPose latestLeftPose = new FilteredHandPose();
    private readonly FilteredHandPose latestRightPose = new FilteredHandPose();

    private void Start()
    {
        Application.targetFrameRate = targetSampleRate;
        sendInterval = 1.0 / Mathf.Max(1, targetSampleRate);
        nextSendTime = Time.unscaledTimeAsDouble;

        try { udpLeft = new UdpClient(leftHandPort) { Client = { Blocking = false } }; } catch { }
        try { udpRight = new UdpClient(rightHandPort) { Client = { Blocking = false } }; } catch { }

        tempEP = new IPEndPoint(IPAddress.Any, 0);

        ResetFilters();

        if (debugText) debugText.text = "READY - Waiting for Handshake";
    }

    private void Update()
    {
        HandleHandshake(udpLeft, ref clientLeftEP, ref isLeftConnected);
        HandleHandshake(udpRight, ref clientRightEP, ref isRightConnected);

        HandleGestures();
    }

    private void LateUpdate()
    {
        double timestamp = Time.unscaledTimeAsDouble;

        if (isPositionActive)
        {
            if (ValidateSkeleton())
            {
                if (HasTrackingOriginDiscontinuity()) InvalidateFrozenReference();
                else AcquireHands(timestamp);
            }
            else ResetTrackingValidation();
        }

        if (timestamp + SendTimeTolerance < nextSendTime) return;

        if (isPositionActive) PublishLatestHands(timestamp);

        // Preserve the send phase during normal frame quantization. If frames were
        // missed, drop those slots instead of sending duplicate samples.
        nextSendTime += sendInterval;
        if (nextSendTime <= timestamp) nextSendTime = timestamp + sendInterval;
    }

    bool ValidateSkeleton()
    {
        if (bodySkeleton == null || !bodySkeleton.IsInitialized || !bodySkeleton.IsDataValid) return false;
        if (cachedChest == null)
        {
            foreach (var bone in bodySkeleton.Bones)
            {
                if (bone.Id == OVRSkeleton.BoneId.Body_Chest)
                {
                    cachedChest = bone.Transform;
                    return IsFinitePose(cachedChest);
                }
            }
            return false;
        }
        return IsFinitePose(cachedChest);
    }

    void HandleGestures()
    {
        // ---------------------------------------------------------
        // REQUIREMENT 1: ONLY DETECT WHEN HEADSET IS WORN
        // ---------------------------------------------------------
        if (OVRManager.instance != null && !OVRManager.instance.isUserPresent)
        {
            // Reset gesture state immediately if headset is removed
            isGestureCharged = false;
            currentHoldTime = 0f;
            return;
        }

        bool isPinchingLeft = CheckPinch(dexmoLeftThumbTip, dexmoLeftIndexTip);
        // bool isPinchingRight = CheckPinch(dexmoRightThumbTip, dexmoRightIndexTip);
        bool isPinchingRight = true;
        bool areBothPinching = isPinchingLeft && isPinchingRight;

        // 2. State Machine
        if (areBothPinching)
        {
            currentHoldTime += Time.deltaTime;

            // --- PHASE A: CHARGING ---
            if (currentHoldTime < holdTimeRequired)
            {
                isGestureCharged = false;

                if (debugText)
                {
                    float percentage = Mathf.Clamp01(currentHoldTime / holdTimeRequired);
                    string bar = new string('=', (int)(percentage * 15));
                    debugText.text = $"HOLDING... [{bar}]";
                }
            }
            // --- PHASE B: CHARGED (READY) ---
            else if (currentHoldTime >= holdTimeRequired && currentHoldTime <= maxGestureDuration)
            {
                isGestureCharged = true;

                if (debugText)
                {
                    debugText.text = "<color=green>>> RELEASE TO TOGGLE <<</color>";
                }
            }
            // --- PHASE C: TIMEOUT (RESET) ---
            // REQUIREMENT 2: Handlers for holding too long
            else
            {
                isGestureCharged = false; // Reset the charge

                if (debugText)
                {
                    debugText.text = "<color=red>TIMEOUT - Release and try again</color>";
                }
            }
        }
        else
        {
            // --- RELEASE PHASE ---

            if (isGestureCharged)
            {
                // Action triggered only if 'isGestureCharged' was still true at release moment
                ToggleCaptureState();
            }

            // Reset flags
            isGestureCharged = false;
            currentHoldTime = 0f;

            // Idle Text
            if (!isCountingDown && !isPositionActive && debugText)
            {
                debugText.text = referenceInvalidatedByOrigin
                    ? "<color=red>TRACKING ORIGIN CHANGED - Restart capture</color>"
                    : "READY - Pinch Hold & Release";
            }
        }
    }

    bool CheckPinch(Transform a, Transform b)
    {
        if (a == null || b == null) return false;
        return (a.position - b.position).sqrMagnitude < (pinchThreshold * pinchThreshold);
    }

    void ToggleCaptureState()
    {
        if (isPositionActive || isCountingDown) StopCapture();
        else StartCoroutine(StartCaptureSequence());
    }

    void StopCapture()
    {
        StopAllCoroutines();
        isCountingDown = false;
        isPositionActive = false;
        hasFrozenReference = false;
        hasReferenceContinuitySample = false;
        referenceInvalidatedByOrigin = false;
        ResetTrackingValidation();
        if (debugText) debugText.text = "<color=red>STOPPED</color>";
    }

    IEnumerator StartCaptureSequence()
    {
        isCountingDown = true;
        referenceInvalidatedByOrigin = false;

        float prepTimer = preparationDelay;
        while (prepTimer > 0)
        {
            prepTimer -= Time.deltaTime;
            if (debugText)
            {
                debugText.text = $"<color=orange>GET READY...</color>\n{prepTimer:F1}";
            }
            yield return null;
        }

        // Initialize
        ResetFilters();
        ResetTrackingValidation();
        ResetUdpSendStatus();
        hasFrozenReference = false;
        hasReferenceContinuitySample = false;

        yield return StartCoroutine(CalibrateFrozenReference());

        if (hasFrozenReference && ValidateSkeleton() &&
            IsFinitePose(dexmoLeftWrist) && IsFinitePose(dexmoRightWrist))
        {
            nextSendTime = Time.unscaledTimeAsDouble;
            isPositionActive = true;
        }
        else
        {
            if (debugText) debugText.text = "<color=red>Reference calibration failed</color>";
            isCountingDown = false;
            yield break;
        }

        if (debugText) debugText.text = "<color=green>CONTROL ACTIVE</color>";
        isCountingDown = false;
    }

    void ResetFilters()
    {
        filterPosLeft = new DexmoOneEuroFilter(positionMinCutoff, positionBeta);
        filterPosRight = new DexmoOneEuroFilter(positionMinCutoff, positionBeta);
        filterRotLeft = new DexmoOneEuroFilterQuaternion(
            rotationMinCutoff, rotationBeta, rotationDerivativeCutoff);
        filterRotRight = new DexmoOneEuroFilterQuaternion(
            rotationMinCutoff, rotationBeta, rotationDerivativeCutoff);
    }

    void ResetHandFilters(bool isLeft)
    {
        if (isLeft)
        {
            filterPosLeft = new DexmoOneEuroFilter(positionMinCutoff, positionBeta);
            filterRotLeft = new DexmoOneEuroFilterQuaternion(
                rotationMinCutoff, rotationBeta, rotationDerivativeCutoff);
        }
        else
        {
            filterPosRight = new DexmoOneEuroFilter(positionMinCutoff, positionBeta);
            filterRotRight = new DexmoOneEuroFilterQuaternion(
                rotationMinCutoff, rotationBeta, rotationDerivativeCutoff);
        }
    }

    void ResetTrackingValidation()
    {
        trackingLeft.Reset();
        trackingRight.Reset();
        latestLeftPose.isValid = false;
        latestRightPose.isValid = false;
    }

    IEnumerator CalibrateFrozenReference()
    {
        int requiredSamples = Mathf.Max(1, referenceCalibrationSamples);
        int collectedSamples = 0;
        Vector3 positionSum = Vector3.zero;
        Vector4 rotationSum = Vector4.zero;
        Vector3 positionAnchor = Vector3.zero;
        Quaternion rotationAnchor = Quaternion.identity;

        double calibrationStart = Time.unscaledTimeAsDouble;

        while (referenceCalibrationTimeout <= 0f ||
               Time.unscaledTimeAsDouble - calibrationStart < referenceCalibrationTimeout)
        {
            if (!ValidateSkeleton() || !IsFinitePose(cachedChest))
            {
                collectedSamples = 0;
                positionSum = Vector3.zero;
                rotationSum = Vector4.zero;
                yield return null;
                continue;
            }

            Vector3 position = cachedChest.position;
            Quaternion rotation = cachedChest.rotation;
            bool stable = collectedSamples == 0 ||
                          ((referenceMaxPositionDeviation <= 0f ||
                            Vector3.Distance(positionAnchor, position) <= referenceMaxPositionDeviation) &&
                           (referenceMaxAngularDeviation <= 0f ||
                            Quaternion.Angle(rotationAnchor, rotation) <= referenceMaxAngularDeviation));

            if (!stable)
            {
                collectedSamples = 0;
                positionSum = Vector3.zero;
                rotationSum = Vector4.zero;
            }

            if (collectedSamples == 0)
            {
                positionAnchor = position;
                rotationAnchor = rotation;
            }
            Quaternion alignedRotation = Quaternion.Dot(rotationAnchor, rotation) < 0f
                ? NegateQuaternion(rotation)
                : rotation;

            positionSum += position;
            rotationSum += new Vector4(
                alignedRotation.x, alignedRotation.y, alignedRotation.z, alignedRotation.w);
            collectedSamples++;

            if (debugText)
            {
                debugText.text = $"<color=yellow>CALIBRATING REFERENCE</color>\n" +
                                 $"{collectedSamples}/{requiredSamples}";
            }

            if (collectedSamples >= requiredSamples)
            {
                frozenReferencePosition = positionSum / collectedSamples;
                frozenReferenceRotation = NormalizeQuaternion(rotationSum);
                hasFrozenReference = true;
                SetReferenceContinuitySample(position, rotation);
                yield break;
            }

            yield return null;
        }
    }

    bool HasTrackingOriginDiscontinuity()
    {
        if (!IsFinitePose(cachedChest)) return false;

        Vector3 currentPosition = cachedChest.position;
        Quaternion currentRotation = cachedChest.rotation;
        if (!hasReferenceContinuitySample)
        {
            SetReferenceContinuitySample(currentPosition, currentRotation);
            return false;
        }

        bool positionJump = trackingOriginJumpDistance > 0f &&
                            Vector3.Distance(previousReferencePosition, currentPosition) >
                            trackingOriginJumpDistance;
        bool rotationJump = trackingOriginJumpAngle > 0f &&
                            Quaternion.Angle(previousReferenceRotation, currentRotation) >
                            trackingOriginJumpAngle;

        SetReferenceContinuitySample(currentPosition, currentRotation);
        return positionJump || rotationJump;
    }

    void SetReferenceContinuitySample(Vector3 position, Quaternion rotation)
    {
        previousReferencePosition = position;
        previousReferenceRotation = rotation;
        hasReferenceContinuitySample = true;
    }

    void InvalidateFrozenReference()
    {
        isPositionActive = false;
        hasFrozenReference = false;
        hasReferenceContinuitySample = false;
        referenceInvalidatedByOrigin = true;
        ResetTrackingValidation();

        if (debugText)
            debugText.text = "<color=red>TRACKING ORIGIN CHANGED - Restart capture</color>";
    }

    Quaternion NegateQuaternion(Quaternion rotation)
    {
        return new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w);
    }

    Quaternion NormalizeQuaternion(Vector4 value)
    {
        float magnitudeSquared = Vector4.Dot(value, value);
        if (magnitudeSquared < Mathf.Epsilon) return Quaternion.identity;

        float inverseMagnitude = 1.0f / Mathf.Sqrt(magnitudeSquared);
        return new Quaternion(
            value.x * inverseMagnitude,
            value.y * inverseMagnitude,
            value.z * inverseMagnitude,
            value.w * inverseMagnitude);
    }

    void AcquireHands(double timestamp)
    {
        AcquireSingleHand(true, timestamp);
        AcquireSingleHand(false, timestamp);
    }

    void AcquireSingleHand(bool isLeft, double timestamp)
    {
        Transform wrist = isLeft ? dexmoLeftWrist : dexmoRightWrist;
        HandTrackingState trackingState = isLeft ? trackingLeft : trackingRight;
        FilteredHandPose latestPose = isLeft ? latestLeftPose : latestRightPose;

        if (!hasFrozenReference)
        {
            latestPose.isValid = false;
            return;
        }
        if (!IsFinitePose(wrist))
        {
            trackingState.Reset();
            latestPose.isValid = false;
            return;
        }

        bool recovered;
        if (!TryAcceptTrackingSample(trackingState, wrist.position, wrist.rotation, timestamp, out recovered))
        {
            latestPose.isValid = false;
            return;
        }
        if (recovered) ResetHandFilters(isLeft);

        Vector3 worldVec = wrist.position - frozenReferencePosition;
        Vector3 localVec = Quaternion.Inverse(frozenReferenceRotation) * worldVec;
        Vector3 mappedPos = new Vector3(-localVec.z, -localVec.x, localVec.y);

        Quaternion rawRel = Quaternion.Inverse(frozenReferenceRotation) * wrist.rotation;
        Quaternion mappedRot = new Quaternion(-rawRel.z, -rawRel.x, rawRel.y, rawRel.w);

        DexmoOneEuroFilter posFilter = isLeft ? filterPosLeft : filterPosRight;
        DexmoOneEuroFilterQuaternion rotFilter = isLeft ? filterRotLeft : filterRotRight;

        latestPose.position = posFilter.Filter(mappedPos, timestamp);
        latestPose.rotation = rotFilter.Filter(mappedRot, timestamp);
        latestPose.isValid = true;
    }

    void PublishLatestHands(double timestamp)
    {
        if (isLeftConnected && latestLeftPose.isValid)
        {
            if (PublishSingleHand(true, udpLeft, clientLeftEP, latestLeftPose))
            {
                leftPacketsSent++;
                lastLeftPacketSentTime = timestamp;
            }
        }
        if (isRightConnected && latestRightPose.isValid)
        {
            if (PublishSingleHand(false, udpRight, clientRightEP, latestRightPose))
            {
                rightPacketsSent++;
                lastRightPacketSentTime = timestamp;
            }
        }

        UpdateUdpSendStatus(timestamp);
    }

    unsafe bool PublishSingleHand(bool isLeft, UdpClient udp, IPEndPoint ep, FilteredHandPose pose)
    {
        if (udp == null || ep == null) return false;

        fixed (byte* ptr = sendBuffer)
        {
            float* fPtr = (float*)ptr;
            fPtr[0] = pose.position.x;
            fPtr[1] = pose.position.y;
            fPtr[2] = pose.position.z;
            fPtr[3] = pose.rotation.x;
            fPtr[4] = pose.rotation.y;
            fPtr[5] = pose.rotation.z;
            fPtr[6] = pose.rotation.w;
        }

        try
        {
            udp.Send(sendBuffer, sendBuffer.Length, ep);
        }
        catch (SocketException)
        {
            return false;
        }
        catch (System.ObjectDisposedException)
        {
            return false;
        }

        if (showDebugPayload && debugText != null)
        {
            debugSB.Clear();
            debugSB.Append(isLeft ? "L: " : "R: ");
            debugSB.Append(pose.position.x.ToString("F3")).Append(", ");
            debugSB.Append(pose.position.y.ToString("F3")).Append(", ");
            debugSB.Append(pose.position.z.ToString("F3"));
            debugText.text = debugSB.ToString();
        }

        return true;
    }

    void ResetUdpSendStatus()
    {
        nextUdpStatusUpdateTime = 0.0;
        lastLeftPacketSentTime = -1.0;
        lastRightPacketSentTime = -1.0;
        leftPacketsSent = 0;
        rightPacketsSent = 0;
    }

    void UpdateUdpSendStatus(double timestamp)
    {
        if (!showUdpSendStatus || showDebugPayload || debugText == null ||
            timestamp < nextUdpStatusUpdateTime)
            return;

        nextUdpStatusUpdateTime = timestamp + UdpStatusRefreshInterval;

        string leftStatus = GetUdpStreamStatus(
            isLeftConnected, latestLeftPose.isValid, lastLeftPacketSentTime,
            leftPacketsSent, timestamp);
        string rightStatus = GetUdpStreamStatus(
            isRightConnected, latestRightPose.isValid, lastRightPacketSentTime,
            rightPacketsSent, timestamp);

        debugText.text = "<color=green>CONTROL ACTIVE</color>\n" +
                         "UDP  L: " + leftStatus + "\n" +
                         "UDP  R: " + rightStatus;
    }

    string GetUdpStreamStatus(
        bool connected,
        bool poseValid,
        double lastPacketSentTime,
        ulong packetsSent,
        double timestamp)
    {
        bool isSending = lastPacketSentTime >= 0.0 &&
                         timestamp - lastPacketSentTime <= UdpSendingIndicatorDuration;

        if (isSending)
            return "<color=green>SENDING</color> (" + packetsSent + ")";
        if (!connected)
            return "<color=orange>NO CLIENT</color>";
        if (!poseValid)
            return "<color=yellow>WAITING FOR TRACKING</color>";
        return "<color=red>SEND FAILED</color>";
    }

    bool TryAcceptTrackingSample(
        HandTrackingState state,
        Vector3 position,
        Quaternion rotation,
        double timestamp,
        out bool recovered)
    {
        recovered = false;
        int requiredSamples = Mathf.Max(1, stableSamplesRequired);

        if (!state.hasPreviousSample)
        {
            SetPreviousTrackingSample(state, position, rotation, timestamp);
            state.stableSampleCount = 1;

            if (requiredSamples == 1)
            {
                state.isReady = true;
                recovered = true;
                return true;
            }
            return false;
        }

        float deltaTime = (float)(timestamp - state.previousTimestamp);
        bool invalidGap = deltaTime <= Mathf.Epsilon ||
                          (maxTrackingSampleGap > 0f && deltaTime > maxTrackingSampleGap);

        bool plausible = !invalidGap;
        if (plausible && maxTrackingSpeed > 0f)
        {
            float speed = Vector3.Distance(position, state.previousPosition) / deltaTime;
            plausible = speed <= maxTrackingSpeed;
        }
        if (plausible && maxTrackingAngularSpeed > 0f)
        {
            float angularSpeed = Quaternion.Angle(state.previousRotation, rotation) / deltaTime;
            plausible = angularSpeed <= maxTrackingAngularSpeed;
        }

        SetPreviousTrackingSample(state, position, rotation, timestamp);

        if (!plausible)
        {
            state.isReady = false;
            state.stableSampleCount = 1;
            return false;
        }

        if (!state.isReady)
        {
            state.stableSampleCount++;
            if (state.stableSampleCount < requiredSamples) return false;

            state.isReady = true;
            recovered = true;
        }

        return true;
    }

    void SetPreviousTrackingSample(
        HandTrackingState state,
        Vector3 position,
        Quaternion rotation,
        double timestamp)
    {
        state.previousPosition = position;
        state.previousRotation = rotation;
        state.previousTimestamp = timestamp;
        state.hasPreviousSample = true;
    }

    bool IsFinitePose(Transform pose)
    {
        if (pose == null) return false;

        Vector3 position = pose.position;
        Quaternion rotation = pose.rotation;
        return IsFinite(position.x) && IsFinite(position.y) && IsFinite(position.z) &&
               IsFinite(rotation.x) && IsFinite(rotation.y) &&
               IsFinite(rotation.z) && IsFinite(rotation.w) &&
               rotation.x * rotation.x + rotation.y * rotation.y +
               rotation.z * rotation.z + rotation.w * rotation.w > Mathf.Epsilon;
    }

    bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    void HandleHandshake(UdpClient udp, ref IPEndPoint ep, ref bool connected)
    {
        if (udp != null && udp.Available > 0)
        {
            try
            {
                byte[] d = udp.Receive(ref tempEP);
                string msg = Encoding.UTF8.GetString(d);
                if (msg.Trim() == "CONNECT")
                {
                    ep = new IPEndPoint(tempEP.Address, tempEP.Port);
                    connected = true;
                    nextUdpStatusUpdateTime = 0.0;
                    if (debugText && !isPositionActive && !isCountingDown)
                        debugText.text = "CLIENT CONNECTED";
                }
            }
            catch { }
        }
    }
}

// ----------------------------------------------------------------------------------
// FILTERS
// ----------------------------------------------------------------------------------
public class DexmoOneEuroFilter
{
    private float _freq, _mincutoff, _beta, _dcutoff;
    private double _lasttime;
    private Vector3 _x, _dx;

    public DexmoOneEuroFilter(float minCutoff, float beta, float dCutoff = 1.0f)
    {
        _mincutoff = minCutoff; _beta = beta; _dcutoff = dCutoff;
        _lasttime = -1.0f;
    }

    public Vector3 Filter(Vector3 value, double timestamp)
    {
        double deltaTime = timestamp - _lasttime;
        if (_lasttime != -1.0 && deltaTime > double.Epsilon)
            _freq = 1.0f / (float)deltaTime;
        _lasttime = timestamp;

        var dvalue = (value - _x) * _freq;
        var dx = Vector3.Lerp(_dx, dvalue, Alpha(_dcutoff));
        var cutoff = _mincutoff + _beta * dx.magnitude;

        _x = Vector3.Lerp(_x, value, Alpha(cutoff));
        _dx = dx;
        return _x;
    }

    private float Alpha(float cutoff)
    {
        var tau = 1.0f / (2.0f * Mathf.PI * cutoff);
        return 1.0f / (1.0f + tau * _freq);
    }
}

public class DexmoOneEuroFilterQuaternion
{
    private readonly float _mincutoff, _beta, _dcutoff;
    private double _lasttime;
    private float _filteredAngularSpeed;
    private Quaternion _previousRaw;
    private Quaternion _filtered;

    public DexmoOneEuroFilterQuaternion(float minCutoff, float beta, float dCutoff = 1.0f)
    {
        _mincutoff = Mathf.Max(minCutoff, Mathf.Epsilon);
        _beta = Mathf.Max(0.0f, beta);
        _dcutoff = Mathf.Max(dCutoff, Mathf.Epsilon);
        _lasttime = -1.0f;
        _previousRaw = Quaternion.identity;
        _filtered = Quaternion.identity;
    }

    public Quaternion Filter(Quaternion qValue, double timestamp)
    {
        Quaternion value = Normalize(qValue);
        if (_lasttime == -1.0f)
        {
            _previousRaw = value;
            _filtered = value;
            _lasttime = timestamp;
            return value;
        }

        if (Quaternion.Dot(_previousRaw, value) < 0.0f)
        {
            value = Negate(value);
        }

        float deltaTime = (float)(timestamp - _lasttime);
        if (deltaTime <= Mathf.Epsilon) return _filtered;
        _lasttime = timestamp;

        float angularSpeed = Quaternion.Angle(_previousRaw, value) * Mathf.Deg2Rad / deltaTime;
        float derivativeAlpha = Alpha(_dcutoff, deltaTime);
        _filteredAngularSpeed = Mathf.Lerp(_filteredAngularSpeed, angularSpeed, derivativeAlpha);

        float cutoff = _mincutoff + _beta * _filteredAngularSpeed;
        float filterAlpha = Alpha(cutoff, deltaTime);

        if (Quaternion.Dot(_filtered, value) < 0.0f)
        {
            value = Negate(value);
        }

        _filtered = Quaternion.Slerp(_filtered, value, filterAlpha);
        _previousRaw = value;
        return _filtered;
    }

    private float Alpha(float cutoff, float deltaTime)
    {
        float tau = 1.0f / (2.0f * Mathf.PI * cutoff);
        return 1.0f / (1.0f + tau / deltaTime);
    }

    private Quaternion Negate(Quaternion q)
    {
        return new Quaternion(-q.x, -q.y, -q.z, -q.w);
    }

    private Quaternion Normalize(Quaternion q)
    {
        float sum = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (sum < Mathf.Epsilon) return Quaternion.identity;
        float magInverse = 1.0f / Mathf.Sqrt(sum);
        return new Quaternion(q.x * magInverse, q.y * magInverse, q.z * magInverse, q.w * magInverse);
    }
}
