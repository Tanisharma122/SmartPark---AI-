/**
 * SmartPark Cloud — Shared Multi-Tenant Client Registry
 * Each client/facility (College, Mall, Commercial Lot, etc.) has its own
 * isolated data folder under ../clients/<client-id>/ containing slots.json,
 * graph.json, data_bundle.js, live_status.json, frame_telemetry.json, and media.
 */
(function (global) {
  const STORAGE_KEY = "smartpark_cloud_facilities_v3";
  const ACTIVE_KEY = "smartpark_cloud_active_id_v3";

  const CATEGORY_META = {
    college: {
      label: "College / University",
      icon: "🎓",
      roles: [
        { key: "student", label: "Student" },
        { key: "faculty", label: "Faculty" },
        { key: "visitor", label: "Visitor" }
      ],
      idPlaceholder: "e.g. 2024CS042 / EMP-109",
      zones: ["Academic Block", "Main Campus Lot", "Entry & Visitor Ring"]
    },
    mall: {
      label: "Shopping Mall",
      icon: "🏬",
      roles: [
        { key: "shopper", label: "Shopper" },
        { key: "vip", label: "VIP / EV" },
        { key: "staff", label: "Mall Staff" }
      ],
      idPlaceholder: "e.g. Loyalty / Vehicle Pass ID",
      zones: ["Atrium Basement", "Food Court Level", "Valet & Express Ring"]
    },
    lot: {
      label: "Commercial Parking Lot",
      icon: "🅿️",
      roles: [
        { key: "hourly", label: "Hourly Driver" },
        { key: "monthly", label: "Monthly Pass" },
        { key: "ev", label: "EV Priority" }
      ],
      idPlaceholder: "e.g. Ticket / Pass Number",
      zones: ["Zone A · Express", "Zone B · Central", "Zone C · Long-Stay"]
    },
    hospital: {
      label: "Hospital / Healthcare",
      icon: "🏥",
      roles: [
        { key: "patient", label: "Patient / Visitor" },
        { key: "doctor", label: "Doctor / Staff" },
        { key: "emergency", label: "Emergency / EV" }
      ],
      idPlaceholder: "e.g. OPD / Staff ID",
      zones: ["OPD Front Bay", "Main Tower Lot", "Ambulance & Staff Wing"]
    },
    airport: {
      label: "Airport / Transit Hub",
      icon: "✈️",
      roles: [
        { key: "dropoff", label: "Short-Stay" },
        { key: "longstay", label: "Long-Stay" },
        { key: "crew", label: "Crew / EV" }
      ],
      idPlaceholder: "e.g. PNR / Boarding / Pass ID",
      zones: ["Terminal Express", "Multi-Level Deck", "Long-Term Ring"]
    }
  };

  const DEFAULT_FACILITIES = [
    {
      id: "dholakpur-institute",
      dataDir: "../clients/dholakpur-institute",
      name: "Dholakpur Institute of Engineering",
      shortName: "Dholakpur Institute",
      crest: "DI",
      category: "college",
      city: "Dholakpur Campus, IN",
      ownerName: "Tanisha Sharma",
      ownerEmail: "admin@dholakpur.edu",
      passcode: "tanisharma",
      totalBays: 59,
      carBays: 44,
      twoWheelerBays: 15,
      evBays: 4,
      cameraId: "CAM-04",
      cctvUrl: "../clients/dholakpur-institute/video-2.mp4",
      yoloUrl: "../clients/dholakpur-institute/test_detection_output.mp4",
      snapshotUrl: "../clients/dholakpur-institute/test_detection_frame45.jpg",
      images: [
        { label: "CAM-04 Overhead Feed", url: "../clients/dholakpur-institute/cam04_clean_thumb.jpg" },
        { label: "YOLOv11 Detection View", url: "../clients/dholakpur-institute/test_detection_frame45.jpg" }
      ],
      isDemo: true,
      createdAt: "2026-11-29T22:00:00Z"
    },
    {
      id: "phoenix-mall",
      dataDir: "../clients/phoenix-mall",
      map3dUrl: "../clients/phoenix-mall/map3d.html",
      overviewUrl: "../clients/phoenix-mall/overview.html",
      name: "Phoenix Mall",
      shortName: "Phoenix Mall",
      crest: "PM",
      category: "mall",
      city: "Phoenix Mall · Cam #01",
      ownerName: "Mall Operations",
      ownerEmail: "parking@phoenixmall.in",
      passcode: "tanisharma",
      totalBays: 10,
      carBays: 10,
      twoWheelerBays: 0,
      evBays: 4,
      cameraId: "PM-CAM-01",
      cctvType: "live_image_stream",
      cctvUrl: "http://124.155.121.218:3000/webcapture.jpg?command=snap&channel=1",
      yoloUrl: "../clients/dholakpur-institute/test_detection_output.mp4",
      snapshotUrl: "../clients/phoenix-mall/night_vision_cam.jpg",
      images: [
        { label: "Night-Vision Lot (PM-CAM-01)", url: "../clients/phoenix-mall/night_vision_cam.jpg" }
      ],
      isLive: true,
      isDemo: true,
      createdAt: "2026-11-30T09:00:00Z"
    }
  ];

  function loadFacilities() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return [...DEFAULT_FACILITIES];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed) || !parsed.length) return [...DEFAULT_FACILITIES];
      const existingIds = new Set(parsed.map(f => f.id));
      const missingDefaults = DEFAULT_FACILITIES.filter(d => !existingIds.has(d.id));
      return [...missingDefaults, ...parsed];
    } catch {
      return [...DEFAULT_FACILITIES];
    }
  }

  function saveFacilities(list) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    } catch (e) {
      console.warn("Could not save facilities to localStorage:", e);
    }
  }

  function getFacilityById(id) {
    const list = loadFacilities();
    return list.find(f => f.id === id) || list[0];
  }

  function getActiveFacility() {
    const params = new URLSearchParams(window.location.search);
    const qId = params.get("facility");
    if (qId) {
      localStorage.setItem(ACTIVE_KEY, qId);
      return getFacilityById(qId);
    }
    const savedId = localStorage.getItem(ACTIVE_KEY);
    return getFacilityById(savedId || "dholakpur-institute");
  }

  function setActiveFacilityId(id) {
    localStorage.setItem(ACTIVE_KEY, id);
  }

  function addFacility(facility) {
    const list = loadFacilities();
    const slug = (facility.name || "parking-lot")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/(^-|-$)/g, "")
      .slice(0, 24);
    const id = `${slug || "lot"}-${Math.floor(1000 + Math.random() * 9000)}`;
    const words = (facility.name || "SP").trim().split(/\s+/);
    const crest = words.length >= 2
      ? (words[0][0] + words[1][0]).toUpperCase()
      : (facility.name || "SP").slice(0, 2).toUpperCase();

    const record = {
      id,
      dataDir: "../clients/dholakpur-institute",
      name: facility.name.trim(),
      shortName: facility.name.trim().slice(0, 28),
      crest,
      category: facility.category || "lot",
      city: facility.city || "India",
      ownerName: facility.ownerName || "Facility Owner",
      ownerEmail: facility.ownerEmail || "",
      passcode: facility.passcode || "tanisharma",
      totalBays: Number(facility.totalBays) || 44,
      carBays: Number(facility.carBays) || 44,
      twoWheelerBays: Number(facility.twoWheelerBays) || 10,
      evBays: Number(facility.evBays) || 4,
      cameraId: facility.cameraId || "CAM-01",
      cctvUrl: facility.cctvUrl || "../clients/dholakpur-institute/video-2.mp4",
      yoloUrl: facility.yoloUrl || "../clients/dholakpur-institute/test_detection_output.mp4",
      snapshotUrl: (facility.images && facility.images[0] && facility.images[0].url) || "../clients/dholakpur-institute/cam04_frame.jpg",
      images: Array.isArray(facility.images) && facility.images.length
        ? facility.images
        : [{ label: "Lot Reference View", url: "../clients/dholakpur-institute/cam04_frame.jpg" }],
      isDemo: false,
      createdAt: new Date().toISOString()
    };

    list.push(record);
    saveFacilities(list);
    setActiveFacilityId(record.id);
    return record;
  }

  function deleteFacility(id) {
    if (DEFAULT_FACILITIES.some(d => d.id === id)) return;
    const list = loadFacilities().filter(f => f.id !== id);
    saveFacilities(list);
    if (localStorage.getItem(ACTIVE_KEY) === id) {
      setActiveFacilityId("dholakpur-institute");
    }
  }

  function getYoloApiBase() {
    const params = new URLSearchParams(window.location.search);
    const qApi = params.get("yolo_api");
    if (qApi) {
      const clean = qApi.replace(/\/+$/, "");
      localStorage.setItem("smartpark_yolo_api_v1", clean);
      return clean;
    }
    return localStorage.getItem("smartpark_yolo_api_v1") || "http://localhost:8091";
  }

  global.SmartParkStore = {
    CATEGORY_META,
    loadFacilities,
    getFacilityById,
    getActiveFacility,
    setActiveFacilityId,
    addFacility,
    deleteFacility,
    getYoloApiBase
  };
})(window);
